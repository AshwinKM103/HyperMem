# HyperMem Architecture

Audience: developers who are new to HyperMem and need to understand how the pieces fit together
before making a change. If you only need "how do I configure X" or "how do I call function Y", see
[CONFIGURATION.md](CONFIGURATION.md) and [UTILITIES_API.md](UTILITIES_API.md) instead.

## System Overview

HyperMem builds a three-level **hypergraph memory** (topics → episodes → facts) from raw
conversations, then answers questions against it with a coarse-to-fine retrieval pass. The system
is organized as a six-stage batch pipeline, each stage a standalone script under
`hypermem/main/` that reads the previous stage's output from disk and writes its own output to
`results/<experiment_name>/`:

| Stage | Module                            | Responsibility                                                               | Writes                                       |
| :---: | --------------------------------- | ---------------------------------------------------------------------------- | -------------------------------------------- |
|   1   | `stage1_memory_extraction.py`     | Detect episode boundaries in raw dialogue, summarize each episode            | `episodes/`                                  |
|   2   | `stage2_hypergraph_extraction.py` | Aggregate episodes into topics, extract atomic facts, build hyperedges       | `topics/`, `facts/`, `hypergraphs/`          |
|   3   | `stage3_hypergraph_index.py`      | Build BM25 and dense vector indices over facts/episodes/topics               | `bm25_index/`, `vectors/`                    |
|   4   | `stage4_hypergraph_retrieval.py`  | Top-down retrieval: topics → episodes → facts, with RRF fusion and reranking | `search_results.json`, `retrieval_logs.json` |
|   5   | `stage5_response.py`              | Generate an answer from retrieved evidence via LLM                           | `responses.json`                             |
|   6   | `stage6_eval.py`                  | Score generated answers with an LLM judge (3 rounds, averaged)               | `judged.json`                                |

Each stage is independently runnable and re-runnable; disabling stages 1-3 (via
`StageToggleConfig`, see [CONFIGURATION.md](CONFIGURATION.md)) lets you iterate on retrieval or
generation without re-extracting the hypergraph.

**Providers are pluggable behind `typing.Protocol` contracts** (`hypermem/llm/protocol.py`): the
pipeline talks to LLM, embedding, and reranker services through a fixed interface, so a new
backend only needs to satisfy that interface's method signatures — no inheritance required
(structural typing).

**Logging is structured** (`hypermem/utils/logger.py`): every module gets a `StructuredLogger`
that can emit either human-readable console lines or single-line JSON, controlled by
`HYPERMEM_LOG_FORMAT`. See [LOGGING.md](LOGGING.md).

**Configuration has two parallel surfaces that coexist** (`hypermem/config/`):

- `hypermem/config/__init__.py::ExperimentConfig` — the original, environment-variable-driven
  config every stage script imports directly.
- `hypermem/config/schema.py::HyperMemConfig` — a typed Hydra dataclass schema used by
  `hypermem/pipeline/runner.py` for structured orchestration (checkpointing, metrics).

`PipelineRunner` translates the Hydra tree back into the `HYPERMEM_*` environment variables that
`ExperimentConfig` reads, so both surfaces resolve to the same experiment directory. See
[CONFIGURATION.md](CONFIGURATION.md) for the full mapping.

## Architecture Diagram

```mermaid
flowchart TB
    subgraph Input
        RAW["Raw conversation JSON<br/>(data/locomo10.json)"]
    end

    subgraph "Stage 1: Memory Extraction"
        S1["episode boundary detection<br/>(ConvEpisodeExtractor)"]
    end

    subgraph "Stage 2: Hypergraph Extraction"
        S2A["Topic aggregation<br/>(TopicExtractor)"]
        S2B["Fact extraction<br/>(FactExtractor)"]
        S2C["Hypergraph assembly<br/>(HypergraphExtractor)"]
    end

    subgraph "Stage 3: Index Building"
        S3A["BM25 index<br/>(rank-bm25)"]
        S3B["Dense vector index<br/>(EmbeddingProvider)"]
    end

    subgraph "Stage 4: Retrieval"
        S4A["Topic retrieval (RRF fusion)"]
        S4B["Episode retrieval<br/>(get_connected_episodes)"]
        S4C["Fact retrieval<br/>(get_connected_facts)"]
        S4D["Reranking<br/>(RerankerProvider, optional)"]
    end

    subgraph "Stage 5: Response"
        S5["Answer generation<br/>(LLMProvider)"]
    end

    subgraph "Stage 6: Evaluation"
        S6["LLM-as-judge scoring<br/>(3 rounds, averaged)"]
    end

    subgraph "Pluggable Providers"
        LLM["LLMProvider Protocol<br/>(OpenAIProvider = OpenRouter/vLLM)"]
        EMB["EmbeddingProvider<br/>(Qwen3-Embedding-4B)"]
        RRK["RerankerProvider<br/>(Qwen3-Reranker-4B)"]
    end

    RAW --> S1 --> S2A --> S2B --> S2C
    S2C --> S3A
    S2C --> S3B
    S3A --> S4A
    S3B --> S4A
    S4A --> S4B --> S4C --> S4D --> S5 --> S6

    S1 -.uses.-> LLM
    S2A -.uses.-> LLM
    S2B -.uses.-> LLM
    S3B -.uses.-> EMB
    S4A -.uses.-> EMB
    S4D -.uses.-> RRK
    S5 -.uses.-> LLM
    S6 -.uses.-> LLM
```

_Solid arrows are the on-disk pipeline data flow (each stage reads what the previous stage wrote
under `results/<experiment_name>/`); dashed arrows show which stage calls which pluggable
provider._

## Core Components

### Extraction (`hypermem/extractors/`)

- **`EpisodeExtractor`** / **`ConvEpisodeExtractor`** (`episode_extractor.py`,
  `conv_episode_extractor.py`) — LLM-driven streaming boundary detector. Partitions raw dialogue
  turns into semantically complete episodes, each with a summary and timestamp.
- **`TopicExtractor`** (`topic_extractor.py`) — matches new episodes against existing topics by
  similarity (`TOPIC_MATCH_CONFIDENCE_THRESHOLD`, default 0.6); creates a new topic when no match
  clears the threshold.
- **`FactExtractor`** (`fact_extractor.py`) — extracts atomic, queryable facts from each episode
  and produces the fact-hyperedge linking them.
- **`HypergraphExtractor`** (`hypergraph_extractor.py`) — assembles extractor outputs into the
  `Hypergraph` container (`hypermem/structure.py`).

All four are re-exported from `hypermem/extractors/__init__.py`, which is the intended import
surface for new code (`from hypermem.extractors import FactExtractor`, not the submodule path).

### Indexing (`hypermem/main/stage3_hypergraph_index.py`)

Builds two parallel indices per node type (fact/episode/topic):

- **BM25** (`rank-bm25`), corpus pooling mode set by `bm25_indexing_mode`
  (`"pooled"` = one shared BM25 index across all node types; `"per_level"` = one per type).
- **Dense vectors** via `EmbeddingProvider`, batched at `EMBEDDING_BATCH_SIZE` (256).

Hyperedge embeddings are computed as an attention-weighted sum of member node embeddings, and node
embeddings are updated as `h'_v = h_v + λ · Agg(h_e)` with `λ = node_emb_update_weight` (default
0.5). See [CONFIGURATION.md](./CONFIGURATION.md#paper-defaults) for the exact paper-matching
values.

### Retrieval (`hypermem/main/stage4_hypergraph_retrieval.py`)

`hierarchical_retrieval()` is the entry point; it runs three stages in sequence, matching the
paper's coarse-to-fine traversal:

1. Topic retrieval: BM25 + dense scores fused with Reciprocal Rank Fusion
   (`reciprocal_rank_fusion()`, k=60), top-`k^T` kept.
2. Episode retrieval: `get_connected_episodes()` walks `episode_hyperedges` to find episodes
   linked to the retained topics, weighted by hyperedge importance.
3. Fact retrieval: `get_connected_facts()` walks `fact_hyperedges` the same way for facts linked
   to the retained episodes.

Optional reranking (`rerank_results()`, gated by `use_reranker`) reorders the final candidate set
via `RerankerProvider`.

### Generation (`hypermem/main/stage5_response.py`)

Builds a prompt from retrieved facts/episodes and calls `LLMProvider.generate()` with
`response_format` set for structured (chain-of-thought or direct) answers, capped at
`RESPONSE_MAX_TOKENS` (4096).

### Evaluation (`hypermem/main/stage6_eval.py`)

`locomo_grader()` asks an LLM judge (default `gpt-4o-mini`) whether a generated response matches
the gold answer, run 3 times per question and averaged. Also computes reference NLP metrics
(ROUGE, BLEU, METEOR, F1, semantic similarity) for supplementary reporting.

## Module Organization

```
hypermem/
├── config/
│   ├── __init__.py          # ExperimentConfig — env-var driven (legacy, still primary)
│   ├── schema.py             # HyperMemConfig — typed Hydra dataclass schema
│   └── constants.py          # Centralized magic numbers (Phase 2A/3)
├── extractors/
│   ├── __init__.py           # Public re-export surface
│   ├── episode_extractor.py
│   ├── conv_episode_extractor.py
│   ├── topic_extractor.py
│   ├── fact_extractor.py
│   └── hypergraph_extractor.py
├── llm/
│   ├── protocol.py           # LLMProvider Protocol + LLMError
│   ├── llm_provider.py       # Factory/wrapper selecting a concrete provider
│   ├── openai_provider.py    # OpenAI-compatible impl (OpenRouter, vLLM)
│   ├── embedding_provider.py # HTTP client for embedding services
│   └── reranker_provider.py  # HTTP client for reranker services
├── main/                     # Six pipeline stage entry points + eval.py orchestrator
│   ├── eval.py
│   ├── stage1_memory_extraction.py
│   ├── stage2_hypergraph_extraction.py
│   ├── stage3_hypergraph_index.py
│   ├── stage4_hypergraph_retrieval.py
│   ├── stage5_response.py
│   └── stage6_eval.py
├── pipeline/                  # Structured (Hydra-based) orchestration layer
│   ├── runner.py              # PipelineRunner — subprocess-orchestrates main/stage*.py
│   ├── checkpoint_manager.py  # Per-stage JSON checkpoints
│   ├── metrics_tracker.py     # Metrics collection (+ optional wandb)
│   └── experiment_context.py
├── prompts/                   # Prompt templates per extraction/generation task
├── utils/                     # Utility modules — see UTILITIES_API.md
│   ├── logger.py
│   ├── datetime_utils.py
│   ├── async_utils.py         # NEW (Phase 3)
│   ├── file_io.py             # NEW (Phase 3)
│   ├── serialization.py       # NEW (Phase 3)
│   └── validation.py          # NEW (Phase 3)
├── structure.py                # Hypergraph, FactNode/Hyperedge, EpisodeNode/Hyperedge, TopicNode
└── types.py                    # Episode, Fact, Topic dataclasses
```

`hypermem/main/` and `hypermem/pipeline/` are two different orchestration layers: `main/eval.py`
runs stages directly as `python -m` subprocesses with argparse (`--start`/`--end`/`--stages`);
`pipeline/runner.py` is a newer, Hydra-config-driven orchestrator with checkpointing and rollback,
used by `hypermem/main/train.py`. Stage scripts (`stage1..6_*.py`) are never imported or modified
by either orchestrator — both invoke them as subprocesses and let them read
`hypermem.config.ExperimentConfig` from the environment.

## Data Flow

```mermaid
flowchart LR
    A["Episode\n(types.py)"] -->|"topic aggregation"| B["Topic\n(types.py)"]
    A -->|"fact extraction"| C["Fact\n(types.py)"]
    B -->|"from_topic()"| B2["TopicNode\n(structure.py)"]
    A -->|"from_episode()"| A2["EpisodeNode\n(structure.py)"]
    C -->|"from_fact()"| C2["FactNode\n(structure.py)"]
    A2 & B2 -->|"add_hyperedge('episode', ...)"| EH["EpisodeHyperedge"]
    C2 & A2 -->|"add_hyperedge('fact', ...)"| FH["FactHyperedge"]
    EH & FH & A2 & B2 & C2 -->|"Hypergraph.to_dict()"| JSON["hypergraphs/*.json\n(disk)"]
    JSON -->|"stage3: index build"| IDX["BM25 + vector indices"]
    IDX -->|"stage4: hierarchical_retrieval()"| RET["search_results.json"]
    RET -->|"stage5: generate()"| RESP["responses.json"]
    RESP -->|"stage6: locomo_grader()"| JUDGE["judged.json"]
```

_Each domain dataclass (`Episode`/`Fact`/`Topic` in `types.py`) has a matching hypergraph node
class (`EpisodeNode`/`FactNode`/`TopicNode` in `structure.py`) with `from_*()`/`to_*()` converters;
the node classes add hypergraph-specific fields (hyperedge membership, bidirectional links) on top
of the plain domain fields._

## Key Interfaces and Protocols

### `LLMProvider` (`hypermem/llm/protocol.py`)

```python
class LLMProvider(Protocol):
    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str: ...

    async def test_connection(self) -> bool: ...

    def __repr__(self) -> str: ...
```

Structural typing: a class conforms by defining these methods with compatible signatures, without
inheriting from the Protocol. `hypermem/llm/llm_provider.py::LLMProvider` (the concrete factory
class, distinct in name only from the Protocol above — see note in
[DEVELOPMENT.md](DEVELOPMENT.md)) currently instantiates `OpenAIProvider` for
`provider_type="openai"`, and raises `ValueError` for anything else. Adding a new backend means
adding a new provider class satisfying the Protocol and a new branch in that factory.

### `Hypergraph` (`hypermem/structure.py`)

The in-memory container for the three-level graph. Key methods:

- `add_node(layer, node_id, **kwargs)` / `add_hyperedge(layer, hyperedge_id, **kwargs)` —
  `layer` is one of `"fact"`, `"episode"`, `"topic"` (nodes) or `"fact"`, `"episode"`
  (hyperedges — topics have no hyperedge of their own).
- `validate_bidirectional_links()` — walks every node ↔ hyperedge reference and returns a dict of
  error lists, keyed by link type (e.g. `"fact_node_to_hyperedge"`). Empty dict means consistent.
- `to_dict()` / `from_dict()` — round-trip to plain JSON-compatible dicts (uses pydantic
  `model_dump(mode="json")` internally, distinct from the generic `hypermem.utils.serialization`
  helpers used elsewhere).

### `ExperimentConfig` (`hypermem/config/__init__.py`)

Class-level attributes (not instance attributes) read once at import time from `HYPERMEM_*`
environment variables. Every stage script does `from hypermem.config import ExperimentConfig` and
reads its class attributes directly. See [CONFIGURATION.md](CONFIGURATION.md) for the full
reference.
