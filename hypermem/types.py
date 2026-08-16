"""
Core Data Types for HyperMem Hypergraph Memory System.

Defines the fundamental data structures for representing memory across three
hierarchical levels: facts (atomic knowledge), episodes (conversation segments),
and topics (thematic groupings).

Core types:
    - Episode: Temporally-grounded conversation segment with LLM-generated summary
    - Fact: Atomic knowledge unit extracted from episodes with temporal/spatial context
    - Topic: Thematic abstraction grouping related episodes
    - RawDataType: Enumeration of content modalities (conversation, email, etc.)

Hierarchy:
    Level 3 (Topic): Long-horizon themes grouping related episodes
    Level 2 (Episode): Conversation segments with temporal grounding
    Level 1 (Fact): Atomic queryable knowledge units

Serialization:
    All types support to_dict() for JSON-compatible serialization. Timestamps
    are converted to ISO 8601 format for portability.

Example:
    >>> import datetime
    >>> ep = Episode(event_id="ep_001", user_id_list=["user1"],
    ...             original_data=[...], timestamp=datetime.datetime.now(),
    ...             summary="Conversation summary")
    >>> fact = Fact(fact_id="fact_001", content="Key information",
    ...            episode_ids=["ep_001"], topic_id="topic_001")
    >>> topic = Topic(topic_id="topic_001", title="Topic Title",
    ...              summary="Topic summary", episode_ids=["ep_001"], ...)
"""

from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any

from hypermem.utils.datetime_utils import to_iso_format

logger = logging.getLogger(__name__)


class RawDataType(Enum):
    """Types of content that can be processed."""
    CONVERSATION = "Conversation"


@dataclass
class Episode:
    """Episode representing a temporally contiguous conversation segment.

    An episode is a semantically cohesive dialogue turn sequence that describes
    a single event or topic. Extracted from raw conversations during Stage 1
    by the episode boundary detector.

    Attributes:
        event_id: Unique identifier for this episode (e.g. "episode_001").
            Must be non-empty. Primary key in hypergraph.
        user_id_list: List of user IDs participating in this episode.
        original_data: Raw conversation turns (list of dicts with speaker/text/timestamp).
            Must be non-empty. Preserved for traceability.
        timestamp: Datetime of episode start/first turn. Used for temporal retrieval
            and as a pivot for episode grouping into topics.
        summary: LLM-generated summary of the episode (1-2 sentences). Covers the
            key event or topic. Must be non-empty. Used in retrieval and context.

        participants: Optional list of participant names/aliases (enriched from
            user_id_list if available).
        type: Content type enum (currently only CONVERSATION). May expand to
            support images, documents, etc.
        keywords: Optional extracted keywords for the episode (for faceted search).
        subject: Optional single-line topic subject (e.g., "User's birthday party").
        episode_description: Optional detailed description beyond summary (for
            disambiguation or debugging).

    Validation:
        __post_init__ enforces non-empty event_id, original_data, and summary.
        These are the minimum required for hypergraph construction.

    Methods:
        to_dict(): Serialize to Python dict (JSON-compatible).
        __repr__: Brief string representation for logging.

    Example:
        >>> import datetime
        >>> ep = Episode(
        ...     event_id="ep_001",
        ...     user_id_list=["user_123", "user_456"],
        ...     original_data=[
        ...         {"speaker": "user_123", "text": "Hi, how are you?"},
        ...         {"speaker": "user_456", "text": "Great, thanks for asking!"}
        ...     ],
        ...     timestamp=datetime.datetime.now(),
        ...     summary="Casual greeting exchange"
        ... )
        >>> print(ep)  # Uses __repr__
        >>> ep_dict = ep.to_dict()  # For JSON serialization
    """
    event_id: str
    user_id_list: list[str]
    original_data: list[dict[str, Any]]
    timestamp: datetime.datetime
    summary: str

    participants: list[str] | None = None
    type: RawDataType | None = None
    keywords: list[str] | None = None
    subject: str | None = None
    episode_description: str | None = None

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id is required")
        if not self.original_data:
            raise ValueError("original_data is required")
        if not self.summary:
            raise ValueError("summary is required")

    def __repr__(self) -> str:
        return f"Episode(event_id={self.event_id}, original_data={self.original_data}, timestamp={self.timestamp}, summary={self.summary})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "user_id_list": self.user_id_list,
            "original_data": self.original_data,
            "timestamp": to_iso_format(self.timestamp),
            "summary": self.summary,
            "participants": self.participants,
            "type": str(self.type.value) if self.type else None,
            "keywords": self.keywords,
            "subject": self.subject,
            "episode_description": self.episode_description,
        }


@dataclass
class Fact:
    """Core information unit extracted from episodes (Level 1 of hypergraph).

    A fact is a semantically complete, atomic knowledge statement that can
    directly answer user queries. Extracted during Stage 2 from episodes.
    Linked to its parent topic and source episodes via hyperedges.

    Attributes:
        fact_id: Unique identifier (e.g., "fact_ep001_001"). Primary key.
        content: The fact statement itself (e.g., "John was born in 1990").
            Atomic and queryable; typically 1-2 sentences.
        episode_ids: List of episode IDs from which this fact was extracted.
            Usually a single episode, but can reference multiple if identical fact
            appears in multiple episodes.
        topic_id: ID of the topic that groups this fact's episodes.
            Used to navigate hypergraph top-down (topic → episodes → facts).

        confidence: Extraction confidence (0.0-1.0). Lower values indicate uncertainty
            from LLM extraction. Used for ranking in retrieval. Default 0.8.
        temporal: Optional temporal context (e.g., "2025-01-15", "last week").
            Parsed and used for temporal-sensitive retrieval.
        spatial: Optional spatial context (e.g., "New York", "office building").
            Used for location-based filtering in future work.
        keywords: Optional extracted keywords for keyword search index. Defaults to
            empty list if not provided.
        query_patterns: Optional example query patterns this fact can answer
            (e.g., ["When was X born?", "X's birth year"]). Used for query-fact
            similarity in retrieval. Defaults to empty list.
        timestamp: Optional datetime for temporal indexing. Defaults to None;
            typically copied from parent episode.

    Methods:
        to_dict(): Serialize to Python dict (JSON-compatible, timestamps ISO format).
        to_text(): Format fact with optional temporal/spatial context for LLM input.
        __repr__: Brief representation with fact_id and content preview.

    Example:
        >>> fact = Fact(
        ...     fact_id="fact_ep001_001",
        ...     content="Alice and Bob met for coffee on Monday",
        ...     episode_ids=["ep_001"],
        ...     topic_id="topic_001",
        ...     temporal="Monday",
        ...     spatial="cafe",
        ...     confidence=0.95
        ... )
        >>> print(fact.to_text())  # "Alice and Bob met... (Time: Monday; Location: cafe)"
    """
    fact_id: str
    content: str
    episode_ids: list[str]
    topic_id: str

    confidence: float = 0.8
    temporal: str | None = None
    spatial: str | None = None
    keywords: list[str] | None = None
    query_patterns: list[str] | None = None
    timestamp: datetime.datetime | None = None

    def __post_init__(self) -> None:
        if self.keywords is None:
            self.keywords = []
        if self.query_patterns is None:
            self.query_patterns = []

    def __repr__(self) -> str:
        content_preview = self.content[:50] + "..." if len(self.content) > 50 else self.content
        return f"Fact(id={self.fact_id}, content='{content_preview}')"

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "content": self.content,
            "episode_ids": self.episode_ids,
            "topic_id": self.topic_id,
            "confidence": self.confidence,
            "temporal": self.temporal,
            "spatial": self.spatial,
            "keywords": self.keywords,
            "query_patterns": self.query_patterns,
            "timestamp": to_iso_format(self.timestamp) if self.timestamp else None
        }

    def to_text(self) -> str:
        parts = [self.content]
        if self.temporal:
            parts.append(f"Time: {self.temporal}")
        if self.spatial:
            parts.append(f"Location: {self.spatial}")
        if len(parts) > 1:
            return f"{parts[0]} ({'; '.join(parts[1:])})"
        return self.content


@dataclass
class Topic:
    """Thematic abstraction grouping related episodes (Level 3 of hypergraph).

    A topic represents a long-horizon theme or persistent activity that spans
    multiple episodes. Created during Stage 2 by topic aggregation; episodes
    under the same topic are linked via weighted hyperedges.

    Attributes:
        topic_id: Unique identifier (e.g., "topic_001"). Primary key in hypergraph.
            Must be non-empty.
        title: Short topic name (e.g., "Project X Development", "Birthday Planning").
            Must be non-empty. Used in topic retrieval and display.
        summary: LLM-generated summary of the topic (2-3 sentences). Covers the
            common theme across episodes. Must be non-empty.
        episode_ids: List of episode IDs grouped under this topic. Must be non-empty
            (a topic must contain at least one episode). Ordered by timestamp.
        timestamp: Datetime of topic creation or earliest episode. Used for temporal
            context and ordering.
        user_id_list: List of users involved in episodes of this topic.

        participants: Optional list of participant names (enriched from user_id_list).
        keywords: Optional extracted keywords for the topic (for keyword search).

    Validation:
        __post_init__ enforces non-empty topic_id, title, summary, and episode_ids.
        These are the minimum required for retrieval and context generation.

    Methods:
        to_dict(): Serialize to Python dict (JSON-compatible, timestamps ISO format).
        __repr__: Brief string representation with episode count.

    Hierarchical structure (three-level hypergraph):
        - Level 3 (Topic): Grouped related episodes [this class]
        - Level 2 (Episode): Conversation segments with facts
        - Level 1 (Fact): Atomic knowledge units

    Retrieval flow:
        1. Query → top-k topics (BM25 + dense fusion)
        2. Topics → episodes within selected topics
        3. Episodes → facts within selected episodes
        4. Facts + context → LLM answer generation

    Example:
        >>> topic = Topic(
        ...     topic_id="topic_001",
        ...     title="John's Trip to Japan",
        ...     summary="John traveled to Japan in Summer 2025...",
        ...     episode_ids=["ep_001", "ep_002", "ep_003"],
        ...     timestamp=datetime.datetime(2025, 5, 1),
        ...     user_id_list=["user_123"]
        ... )
        >>> print(topic)  # "Topic(topic_id=topic_001, title=..., episode_count=3)"
    """
    topic_id: str
    title: str
    summary: str
    episode_ids: list[str]
    timestamp: datetime.datetime
    user_id_list: list[str]

    participants: list[str] | None = None
    keywords: list[str] | None = None

    def __post_init__(self) -> None:
        if not self.topic_id:
            raise ValueError("topic_id is required")
        if not self.title:
            raise ValueError("title is required")
        if not self.summary:
            raise ValueError("summary is required")
        if not self.episode_ids:
            raise ValueError("episode_ids is required")

    def __repr__(self) -> str:
        return f"Topic(topic_id={self.topic_id}, title={self.title}, episode_count={len(self.episode_ids)})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "title": self.title,
            "summary": self.summary,
            "episode_ids": self.episode_ids,
            "timestamp": to_iso_format(self.timestamp),
            "user_id_list": self.user_id_list,
            "participants": self.participants,
            "keywords": self.keywords,
        }
