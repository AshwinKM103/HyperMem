"""
HyperMem: Hypergraph-based Memory System for Long-term Conversational QA.

HyperMem implements a three-layer hypergraph structure for long-horizon memory
extraction and retrieval in conversational QA systems. The hierarchy layers
are:

- L1 (Fact layer): Atomic knowledge units extracted from episodes, connected
  via fact hyperedges that define roles (core, context, detail, temporal, causal).
- L2 (Episode layer): Conversation segments with temporally-grounded summaries,
  connected via episode hyperedges that assign narrative roles (initiating,
  developing, climax, concluding, recurring, background, key_moment, transition).
- L3 (Topic layer): Thematic abstractions grouping related episodes under
  long-horizon themes or persistent activities.

Key exports:
    - Episode, Fact, Topic: Core data types (L1-L3 hierarchy)
    - Hypergraph: Container for the complete three-layer structure
    - FactNode, EpisodeNode, TopicNode: Graph nodes (Pydantic BaseModel)
    - FactHyperedge, EpisodeHyperedge: Hyperedges with role/weight mappings
    - FactRole, EpisodeRole: Enum types for role assignments

Example:
    >>> from hypermem import Hypergraph, Topic, Episode, Fact
    >>> hg = Hypergraph()
    >>> topic = Topic(topic_id="t1", title="...", summary="...",
    ...              episode_ids=["e1"], timestamp=..., user_id_list=[...])
    >>> hg.add_node("topic", topic.topic_id, title=topic.title, ...)
"""

from hypermem.structure import (
    EpisodeHyperedge,
    EpisodeNode,
    EpisodeRole,
    FactHyperedge,
    FactNode,
    FactRole,
    Hypergraph,
    TopicNode,
)
from hypermem.types import Episode, Fact, RawDataType, Topic

__version__ = "0.1.0"
__all__ = [
    # Types
    "Episode",
    "Fact",
    "Topic",
    "RawDataType",
    # Structure
    "Hypergraph",
    "FactNode",
    "EpisodeNode",
    "TopicNode",
    "FactHyperedge",
    "EpisodeHyperedge",
    "FactRole",
    "EpisodeRole",
]
