"""
HyperMem: Hypergraph-based Memory System for Long-term Conversational QA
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
