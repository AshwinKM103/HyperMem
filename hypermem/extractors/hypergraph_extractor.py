"""Hypergraph assembler — stage 4, the terminal step of the HyperMem write path.

This module assembles the outputs of the three LLM-backed extractors into one three-layer
`Hypergraph`, wires the bidirectional links between layers, and validates the result. It is the
only component that sees every extraction result at once, and the only one that makes no LLM
calls: it is pure, synchronous and deterministic.

That purity is the reason it is a separate module. Graph assembly can be unit-tested with
fixture dataclasses and no model access, and can be replayed over cached extraction results
(see `hypermem_runs/`, `outputs/`) without re-paying for LLM calls.

It takes `episodes` from `ConvEpisodeExtractor`, `topic_extract_result` and
`episode_hyperedge_results` from `TopicExtractor`, and `fact_results` and
`fact_hyperedge_results` from `FactExtractor`, building from `EpisodeNode`, `FactNode`,
`TopicNode` and `Hypergraph` in `hypermem.structure`. The result is a `Hypergraph` with `facts`,
`episodes`, `topics`, `fact_hyperedges` and `episode_hyperedges` populated, consumed downstream
by `hypermem/main/stage3_hypergraph_index.py` and the retrieval stages.

Note the layer numbering: **L1 is facts, L2 is episodes, L3 is topics** — finest to coarsest,
the inverse of extraction order. `build_hypergraph` constructs them L2 → L3 → L1 because fact
nodes cannot attach their hyperedge links until episode nodes exist.

Example:
    Assembling a graph from stage 1-3 results::

        hypergraph = HypergraphExtractor().build_hypergraph(
            episodes=episodes,
            fact_results=fact_results,
            fact_hyperedge_results=fact_hyperedges,
            topic_extract_result=topic_result,
            episode_hyperedge_results=episode_hyperedges,
        )
        print(hypergraph.get_stats())
        # {'facts': 42, 'episodes': 11, 'topics': 4,
        #  'fact_hyperedges': 11, 'episode_hyperedges': 4}
"""

from __future__ import annotations

from typing import Any

from hypermem.extractors.fact_extractor import (
    FactExtractResult,
    FactHyperedgeExtractResult,
)
from hypermem.extractors.topic_extractor import (
    EpisodeHyperedgeExtractResult,
    TopicExtractResult,
)
from hypermem.structure import EpisodeNode, FactNode, Hypergraph, TopicNode
from hypermem.types import Episode
from hypermem.utils.logger import StructuredLogger

logger = StructuredLogger(__name__)


class HypergraphExtractor:
    """Builds the three-layer hypergraph from extraction results. Stateless and LLM-free.

    As the terminal stage, it converts `Episode`, `Topic` and `Fact` objects into `EpisodeNode`,
    `TopicNode` and `FactNode`, attaches the hyperedges produced by stages 2 and 3, and checks
    that every forward link has a matching reverse link.

    Two behaviours are worth knowing about. First, fact hyperedges are merged by episode:
    `FactExtractor` emits one hyperedge per episode with the deterministic ID
    `fact_hyperedge_{episode_id}`, so two topics mining the same episode produce colliding
    hyperedges. Rather than letting one overwrite the other, their `relation` and `weights` maps
    are merged, preserving facts from both. Second, episode-to-fact links are back-patched:
    `EpisodeNode` objects are created in step 1 with `fact_hyperedge_id=""` because fact
    hyperedges do not exist yet, and the field is filled in during step 3. An episode that
    contributed no facts keeps the empty string.

    Assembly degrades rather than raises. A topic with no episode hyperedge is skipped with a
    warning and never becomes an L3 node, though its facts still appear as L1 nodes.
    Bidirectional link validation failures are logged as warnings and the partially linked graph
    is still returned. Callers needing a guaranteed well-formed graph must call
    `hypergraph.validate_bidirectional_links()` themselves and inspect the result.

    Stateless: holds no fields, so a single instance may be reused across conversations.
    """

    def __init__(self) -> None:
        """Initialize the hypergraph builder. Takes no configuration and holds no state."""
    
    def build_hypergraph(
        self,
        episodes: list[Episode],
        fact_results: list[FactExtractResult],
        fact_hyperedge_results: list[FactHyperedgeExtractResult],
        topic_extract_result: TopicExtractResult | None,
        episode_hyperedge_results: list[EpisodeHyperedgeExtractResult]
    ) -> Hypergraph:
        """Assemble the three-layer hypergraph from all extraction results in one pass.

        WHAT IT BUILDS, IN ORDER
            1. **L2 (episodes)** — one `EpisodeNode` per episode, with `fact_hyperedge_id`
               left empty for now.
            2. **L3 (topics)** — one `TopicNode` per topic, each paired with its episode
               hyperedge. Topics lacking a hyperedge are skipped with a warning.
            3. **L1 (facts)** — fact hyperedges merged by `episode_id`, then one `FactNode`
               per fact, each carrying a `{hyperedge_id: role}` map. Step 2's empty
               `fact_hyperedge_id` fields are back-patched here.
            4. **Validation** — `validate_bidirectional_links()`; failures warn, not raise.

        Args:
            episodes: All episodes from stage 1. Becomes the L2 layer.
            fact_results: One per topic, from `FactExtractor.extract_facts`. Facts across all
                results are flattened into a single L1 node set.
            fact_hyperedge_results: One per episode per topic; merged by `episode_id`.
            topic_extract_result: Aggregated topics from stage 2. If `None`, no L3 nodes are
                created and the graph has facts and episodes only.
            episode_hyperedge_results: One per topic, keyed by `topic_id` to match topics.

        Returns:
            The assembled `Hypergraph`. Always returned, even when link validation reports
            errors — inspect `validate_bidirectional_links()` if strictness is required.

        Note:
            Deterministic and side-effect free apart from logging. Safe to re-run over cached
            extraction results to rebuild a graph without re-invoking any LLM.
        """
        logger.info("[HypergraphExtractor] Starting to build complete three-layer hypergraph")
        
        hypergraph = Hypergraph()
        
        # ==================== Step 1: Build L2 Layer - Episode Nodes ====================
        for episode in episodes:
            episode_id = episode.event_id

            episode_node = EpisodeNode.from_episode(
                episode=episode,
                fact_hyperedge_id="",
                hyperedge={}
            )

            hypergraph.episodes[episode_id] = episode_node
            logger.debug(f"  L2 Layer: Added Episode node {episode_id}")

        logger.info(f"  L2 Layer: Added {len(episodes)} Episode nodes")
        
        # ==================== Step 2: Build L3 Layer - Topic Nodes ====================
        topics = []
        if topic_extract_result:
            topics = topic_extract_result.topics
        
        # Build episode hyperedge mapping
        episode_hyperedge_map = {}  # topic_id -> EpisodeHyperedge
        for episode_hyperedge_result in episode_hyperedge_results:
            if episode_hyperedge_result.episode_hyperedge:
                topic_id_val = episode_hyperedge_result.topic_id
                episode_hyperedge_map[topic_id_val] = episode_hyperedge_result.episode_hyperedge
        
        # Add topic nodes and episode hyperedges
        for topic in topics:
            topic_id_val = topic.topic_id

            episode_hyperedge = episode_hyperedge_map.get(topic_id_val)

            if not episode_hyperedge:
                logger.warn(f"  Topic {topic_id_val}: No episode hyperedge, skipping")
                continue

            # Add episode hyperedge
            hypergraph.add_hyperedge(
                layer="episode",
                hyperedge_id=episode_hyperedge.id,
                relation=episode_hyperedge.relation,
                weights=episode_hyperedge.weights,
                topic_node_id=episode_hyperedge.topic_node_id,
                created_at=episode_hyperedge.created_at,
                coherence_score=episode_hyperedge.coherence_score
            )

            # Create TopicNode
            topic_node = TopicNode.from_topic(
                topic=topic,
                episode_hyperedge_id=episode_hyperedge.id
            )

            hypergraph.topics[topic_id_val] = topic_node
            logger.debug(f"  L3 Layer: Added topic node {topic_id_val}")

        logger.info(f"  L3 Layer: Added {len(topics)} topic nodes")
        
        # ==================== Step 3: Build L1 Layer - Fact Nodes ====================
        # Build fact hyperedge mapping (the same episode may have multiple hyperedges that need merging)
        fact_hyperedge_map: dict[str, Any] = {}  # episode_id -> FactHyperedge (after merging)
        for fact_hyperedge_result in fact_hyperedge_results:
            if fact_hyperedge_result.fact_hyperedge:
                episode_id = fact_hyperedge_result.episode_id
                new_he = fact_hyperedge_result.fact_hyperedge

                if episode_id in fact_hyperedge_map:
                    # Merge relation and weights from multiple hyperedges
                    existing_he = fact_hyperedge_map[episode_id]
                    existing_he.relation.update(new_he.relation)
                    if existing_he.weights and new_he.weights:
                        existing_he.weights.update(new_he.weights)
                    elif new_he.weights:
                        existing_he.weights = new_he.weights
                else:
                    fact_hyperedge_map[episode_id] = new_he
        
        # Collect all facts
        all_facts = []
        for fact_result in fact_results:
            all_facts.extend(fact_result.facts)

        # Add fact nodes
        for fact in all_facts:
            fact_id = fact.fact_id

            # Build hyperedge mapping {hyperedge_id: role}
            hyperedge_dict = {}
            for episode_id in fact.episode_ids:
                fact_hyperedge = fact_hyperedge_map.get(episode_id)
                if fact_hyperedge:
                    role = fact_hyperedge.relation.get(fact_id, "detail")
                    hyperedge_dict[fact_hyperedge.id] = role

            # Create FactNode
            fact_node = FactNode.from_fact(
                fact=fact,
                hyperedge=hyperedge_dict
            )

            hypergraph.facts[fact_id] = fact_node
            logger.debug(f"  L1 Layer: Added fact node {fact_id}")

        logger.info(f"  L1 Layer: Added {len(all_facts)} fact nodes")
        
        # Add fact hyperedges
        for episode_id, fact_hyperedge in fact_hyperedge_map.items():
            hypergraph.fact_hyperedges[fact_hyperedge.id] = fact_hyperedge

            # Update episode's fact_hyperedge_id
            if episode_id in hypergraph.episodes:
                hypergraph.episodes[episode_id].fact_hyperedge_id = fact_hyperedge.id
        
        logger.info(f"  L1 Layer: Added {len(fact_hyperedge_map)} fact hyperedges")

        # ==================== Step 4: Validate Hypergraph Structure ====================
        validation_errors = hypergraph.validate_bidirectional_links()
        if validation_errors:
            logger.warn("[HypergraphExtractor] Hypergraph bidirectional link validation failed:")
            for error_type, error_list in validation_errors.items():
                logger.warn(f"  {error_type}:")
                for error in error_list:
                    logger.warn(f"    - {error}")
        else:
            logger.info("[HypergraphExtractor] Hypergraph bidirectional link validation passed")
        
        logger.info(f"[HypergraphExtractor] Complete three-layer hypergraph built - {hypergraph.get_stats()}")
        
        return hypergraph
    
    def get_hypergraph_summary(self, hypergraph: Hypergraph) -> dict[str, Any]:
        """
        Get summary information of the hypergraph

        Args:
            hypergraph: Hypergraph instance

        Returns:
            Dictionary containing statistics
        """
        stats = hypergraph.get_stats()
        
        # Compute average degrees
        fact_degrees = [
            hypergraph.get_node_degree("fact", node_id)
            for node_id in hypergraph.facts.keys()
        ]
        episode_degrees = [
            hypergraph.get_node_degree("episode", node_id)
            for node_id in hypergraph.episodes.keys()
        ]
        
        fact_hyperedge_degrees = [
            hypergraph.get_hyperedge_degree("fact", hyperedge_id)
            for hyperedge_id in hypergraph.fact_hyperedges.keys()
        ]
        episode_hyperedge_degrees = [
            hypergraph.get_hyperedge_degree("episode", hyperedge_id)
            for hyperedge_id in hypergraph.episode_hyperedges.keys()
        ]

        summary = {
            "stats": stats,
            "avg_fact_degree": sum(fact_degrees) / len(fact_degrees) if fact_degrees else 0,
            "avg_episode_degree": sum(episode_degrees) / len(episode_degrees) if episode_degrees else 0,
            "avg_fact_hyperedge_degree": sum(fact_hyperedge_degrees) / len(fact_hyperedge_degrees) if fact_hyperedge_degrees else 0,
            "avg_episode_hyperedge_degree": sum(episode_hyperedge_degrees) / len(episode_hyperedge_degrees) if episode_hyperedge_degrees else 0,
        }
        
        return summary
    
    def print_hypergraph_structure(self, hypergraph: Hypergraph) -> None:
        """
        Print summary of the hypergraph structure (for debugging)

        Args:
            hypergraph: Hypergraph instance
        """
        logger.info("=" * 80)
        logger.info("Hypergraph Structure Summary")
        logger.info("=" * 80)
        
        summary = self.get_hypergraph_summary(hypergraph)
        
        logger.info("Node Statistics:")
        logger.info(f"  L1 Layer (Facts): {summary['stats']['facts']} nodes")
        logger.info(f"  L2 Layer (Episodes): {summary['stats']['episodes']} nodes")
        logger.info(f"  L3 Layer (Topics): {summary['stats']['topics']} nodes")

        logger.info("\nHyperedge Statistics:")
        logger.info(f"  L1 Layer (Fact Hyperedges): {summary['stats']['fact_hyperedges']}")
        logger.info(f"  L2 Layer (Episode Hyperedges): {summary['stats']['episode_hyperedges']}")

        logger.info("\nAverage Degrees:")
        logger.info(f"  Fact node average degree: {summary['avg_fact_degree']:.2f}")
        logger.info(f"  Episode node average degree: {summary['avg_episode_degree']:.2f}")
        logger.info(f"  Fact hyperedge average degree: {summary['avg_fact_hyperedge_degree']:.2f}")
        logger.info(f"  Episode hyperedge average degree: {summary['avg_episode_hyperedge_degree']:.2f}")
        
        logger.info("=" * 80)
