# HyperMem Extractors

Turns raw conversation transcripts into a validated three-layer hypergraph.

This module is the write path of HyperMem. Everything downstream — indexing
(`hypermem/main/stage3_hypergraph_index.py`), retrieval (`stage4`), response generation
(`stage5`) — consumes the `Hypergraph` object that this module produces. Nothing here reads
from the graph; extractors only build it.

## What an extractor is

An extractor is a stateless, LLM-backed transform from one memory representation to the next.
Each one takes a request object, issues one or more prompted LLM calls, validates and repairs
the JSON that comes back, and returns typed dataclasses. Extractors hold no persistent state
between calls: all continuity (conversation history, the set of topics seen so far) is passed
in by the caller on every invocation.

Three properties follow from that design and explain most of the code you will read here:

- **Every extractor is resumable.** Because state lives in the caller, `stage1` and `stage2`
  can checkpoint between conversations and restart without rebuilding in-memory context.
- **Every extractor validates its own LLM output.** Each has a `_validate_*` method and a
  retry loop that feeds validation errors back to the model as `last_feedback`. Malformed JSON
  is repaired with `json_repair` when available.
- **No extractor writes to disk.** Persistence is the orchestration layer's job.

## The pipeline

```
raw messages
    |
    v
ConvEpisodeExtractor  →  Episode(s)
    |
    v
TopicExtractor  →  Topic(s) + EpisodeHyperedge(s)
    |
    v (Topic + Episode(s))
FactExtractor  →  Fact(s) + FactHyperedge(s)
    |
    +  Episode(s) + Topic(s) + EpisodeHyperedge(s)  ──┐
    |                                                  |
    v                                                  v
HypergraphExtractor  ←──────────────────────────────────
    |
    v
Hypergraph (L1 facts / L2 episodes / L3 topics)
```

Layer numbering is inverted relative to reading order and is a frequent source of confusion:
**L1 is facts, L2 is episodes, L3 is topics.** L1 is the finest granularity, not the first
stage. `HypergraphExtractor.build_hypergraph` builds them in the order L2 → L3 → L1 because
fact nodes need episode nodes to already exist before their hyperedge links can be attached.

### Stage 1: messages to episodes

`ConvEpisodeExtractor.extract_episode` is called once per incoming message, with all prior
messages as history. Most calls return `(None, StatusResult(should_wait=True))` — meaning the
event is still unfolding and the caller should keep buffering. When the LLM detects a topic
shift or a significant time gap, the call returns a complete `Episode` and the caller resets
its history buffer.

This is the only extractor with a `should_wait` protocol, because it is the only one that
consumes an unbounded stream rather than a finished collection.

### Stage 2: episodes to topics

`TopicExtractor.extract_topic` decides whether a new episode belongs to an existing topic or
starts a new one. It batches existing topics (`topic_match_batch_size`, default 10) into LLM
matching calls, then either creates a topic from the episode or updates every matched topic.
Matching is many-to-many: one episode can legitimately extend several topics.

It also produces the **L2 hyperedge**. For each topic, `_build_episode_hyperedge` asks the LLM
to assign every member episode a narrative role (`initiating`, `climax`, `concluding`, …) and
an importance weight, plus a topic-level `coherence_score`. That hyperedge is what makes the
structure a hypergraph rather than a tree: it connects N episodes to one topic in a single
weighted, role-labelled relation.

### Stage 3: topics to facts

`FactExtractor.extract_facts` runs per topic, over that topic's episodes. Stage 1 of its
internal pipeline mines self-contained fact statements — each one must answer a query without
further context, and facts appearing in several episodes are merged into one `Fact` carrying
multiple `episode_ids`. Stage 2 assigns each fact a `FactRole` (`core`, `context`, `detail`,
`temporal`, `causal`) and a weight.

`_build_fact_hyperedges` then emits **one L1 hyperedge per episode**, not per topic. A topic
spanning five episodes yields five `FactHyperedgeExtractResult` objects. This matters at
assembly time and is the reason `HypergraphExtractor` merges hyperedges keyed by `episode_id`.

### Stage 4: assembly

`HypergraphExtractor.build_hypergraph` is pure, synchronous, and makes no LLM calls. It is the
only component that sees all four result types at once. Beyond node creation it does two
non-obvious things:

1. **Merges fact hyperedges by episode.** Because different topics can both produce facts for
   the same episode, their `relation` and `weights` maps are merged into one hyperedge.
2. **Back-patches bidirectional links.** `EpisodeNode` objects are created with
   `fact_hyperedge_id=""` in step 1 and filled in during step 3, once fact hyperedges exist.
   `validate_bidirectional_links()` then checks every forward link has a matching reverse
   link. Validation failures are logged as warnings and do **not** raise — a partially linked
   graph is still returned.

## Usage

The canonical entry points are `hypermem/main/stage1_memory_extraction.py` and
`stage2_hypergraph_extraction.py`. A minimal end-to-end assembly looks like this:

```python
import asyncio

from hypermem.extractors import (
    ConvEpisodeExtractor,
    ConvEpisodeExtractRequest,
    FactExtractor,
    HypergraphExtractor,
    RawData,
    TopicExtractor,
    TopicExtractRequest,
    TopicExtractResult,
)


async def build(messages: list[RawData], llm_provider, user_ids: list[str]):
    # Stage 1: stream messages until boundaries emerge.
    episode_extractor = ConvEpisodeExtractor(llm_provider=llm_provider)
    episodes, history = [], []
    for message in messages:
        request = ConvEpisodeExtractRequest(
            history_raw_data_list=history,
            new_raw_data_list=[message],
            user_id_list=user_ids,
        )
        episode, status = await episode_extractor.extract_episode(request)
        if episode is None:
            history.append(message)   # still unfolding; keep buffering
        else:
            episodes.append(episode)
            history = [message]       # boundary hit; reset the buffer

    # Stage 2: fold episodes into topics one at a time, carrying topics forward.
    topic_extractor = TopicExtractor(llm_provider=llm_provider, topic_match_batch_size=10)
    topics, episode_hyperedges = {}, {}
    for index, episode in enumerate(episodes):
        topic_result, hyperedges = await topic_extractor.extract_topic(
            TopicExtractRequest(
                history_episode_list=episodes[:index],
                new_episode=episode,
                existing_topics=list(topics.values()),
            )
        )
        if topic_result is None:
            continue
        for topic in topic_result.topics:
            topics[topic.topic_id] = topic
        for hyperedge in hyperedges:
            episode_hyperedges[hyperedge.topic_id] = hyperedge

    # Stage 3: facts per topic. Independent per topic, so safe to gather concurrently.
    fact_extractor = FactExtractor(llm_provider=llm_provider)
    episode_by_id = {episode.event_id: episode for episode in episodes}
    fact_results, fact_hyperedges = [], []
    for topic in topics.values():
        topic_episodes = [
            episode_by_id[episode_id]
            for episode_id in topic.episode_ids
            if episode_id in episode_by_id
        ]
        if not topic_episodes:
            continue
        fact_result, hyperedges = await fact_extractor.extract_facts(topic, topic_episodes)
        if fact_result:
            fact_results.append(fact_result)
        fact_hyperedges.extend(hyperedges)

    # Stage 4: assemble. Synchronous, no LLM calls.
    return HypergraphExtractor().build_hypergraph(
        episodes=episodes,
        fact_results=fact_results,
        fact_hyperedge_results=fact_hyperedges,
        topic_extract_result=TopicExtractResult(
            topics=list(topics.values()), action="merged"
        ),
        episode_hyperedge_results=list(episode_hyperedges.values()),
    )
```

Expected shape of the result:

```python
hypergraph = asyncio.run(build(messages, llm_provider, ["u1", "u2"]))
print(hypergraph.get_stats())
# {'facts': 42, 'episodes': 11, 'topics': 4, 'fact_hyperedges': 11, 'episode_hyperedges': 4}
```

### Relationships and invariants

| Producer | Consumer | Carried by |
| --- | --- | --- |
| `ConvEpisodeExtractor` | `TopicExtractor` | `Episode.event_id`, `summary`, `episode_description` |
| `TopicExtractor` | `FactExtractor` | `Topic.episode_ids` selects the episodes to mine |
| `TopicExtractor` | `HypergraphExtractor` | `EpisodeHyperedgeExtractResult.topic_id` |
| `FactExtractor` | `HypergraphExtractor` | `FactHyperedgeExtractResult.episode_id` |

- A topic with no resolvable episodes yields no facts. The orchestrator skips it.
- A topic with no episode hyperedge is dropped at assembly with a warning, so its facts are
  retained as L1 nodes but the L3 node never appears.
- `Fact.episode_ids` is the join key into `fact_hyperedge_map`; a fact referencing an episode
  that produced no hyperedge simply gets an empty `hyperedge` dict.

## Known gaps

- **Retrieval pre-filter is not implemented.** Paper §3.2.2 specifies a lexical and semantic
  pre-filter over candidate topics before LLM matching. `TopicExtractor` currently performs
  O(n_topics) LLM matching directly. Tracked as ADR 0004 G1; this is a cost issue, not a
  ranking or correctness issue. The `SimilarEpisode`, `SimilarTopic`, `SimilarEpisodeResult`,
  and `SimilarTopicResult` dataclasses, and the `similar_episode_result` /
  `similar_topic_result` fields of `TopicExtractResult`, are scaffolding for that work and are
  always `None` on the current code path.
- **`topic_match_confidence_threshold` (default 0.6) is not paper-specified.** It is a
  starting value pending empirical tuning against LoCoMo (ADR 0004 G2).
- **`stage2_hypergraph_extraction.py` calls `TopicExtractor._extract_new_topic` and
  `._build_episode_hyperedge` directly** to seed the first topic, reaching past the public
  `extract_topic` API. Refactoring that into a public seeding method would let the private
  methods change freely.
- **Bidirectional link validation warns rather than raises.** Callers that need a guaranteed
  well-formed graph must check `hypergraph.validate_bidirectional_links()` themselves.

## Testing

Assembly logic is testable without model access: construct `Episode`, `Topic`, `Fact`,
`FactHyperedge`, and `EpisodeHyperedge` fixtures and call
`HypergraphExtractor().build_hypergraph(...)` directly. The three LLM-backed extractors should
be tested with a fake `LLMProvider` whose `generate` returns canned JSON — that also exercises
the `_validate_*` and `json_repair` recovery paths, which are otherwise only hit on real model
misbehaviour.
