"""
Regression tests for TopicExtractor confidence threshold filtering.

This module ensures that TopicExtractor correctly filters topic matches based
on LLM-provided confidence scores, applying a configurable threshold gate
to accept or reject matches.

Key test cases:
    - test_high_confidence_match_is_kept: Verify matches above threshold are accepted
    - test_low_confidence_match_is_dropped_below_threshold: Verify matches below threshold are rejected
    - test_missing_confidence_defaults_to_kept: Verify missing confidence defaults to accepted

See also:
    hypermem.extractors.topic_extractor.TopicExtractor: The class under test
    hypermem.extractors.topic_extractor.TopicExtractor._llm_match_topics: The method under test
"""

import asyncio
import json
from datetime import datetime
from unittest.mock import AsyncMock

from hypermem.extractors.topic_extractor import TopicExtractor
from hypermem.types import Episode, RawDataType, Topic


def _episode() -> Episode:
    return Episode(
        event_id="ep-1",
        user_id_list=["u1"],
        original_data=[{"text": "hi"}],
        timestamp=datetime(2026, 1, 1),
        summary="Discussed marathon training",
        subject="Marathon training",
        type=RawDataType.CONVERSATION,
    )


def _topic() -> Topic:
    return Topic(
        topic_id="topic_abc",
        title="Training for the April marathon",
        summary="Ongoing marathon prep",
        episode_ids=["ep-0"],
        timestamp=datetime(2026, 1, 1),
        user_id_list=["u1"],
    )


def _match_llm(confidence: float) -> AsyncMock:
    provider = AsyncMock()
    provider.generate = AsyncMock(
        return_value=json.dumps(
            {"results": [{"topic_id": "topic_1", "match": True, "confidence": confidence}]}
        )
    )
    return provider


def test_high_confidence_match_is_kept():
    """
    Verify that topic matches with confidence above threshold are retained.

    When TopicExtractor._llm_match_topics() receives an LLM result with
    confidence >= topic_match_confidence_threshold, the matching topic ID
    should be included in the returned list.

    Args:
        None - uses AsyncMock LLM provider with confidence=0.9 and threshold=0.6.

    Raises:
        AssertionError: If the matched topics list does not contain "topic_abc"
            (indicates threshold filter incorrectly rejected the match).

    Example:
        >>> extractor = TopicExtractor(
        ...     llm_provider=_match_llm(0.9), topic_match_confidence_threshold=0.6
        ... )
        >>> matched = asyncio.run(
        ...     extractor._llm_match_topics(episode=episode, existing_topics=[topic])
        ... )
        >>> assert matched == ["topic_abc"]
    """
    extractor = TopicExtractor(llm_provider=_match_llm(0.9), topic_match_confidence_threshold=0.6)
    matched = asyncio.run(
        extractor._llm_match_topics(episode=_episode(), existing_topics=[_topic()])
    )
    # Confidence 0.9 exceeds threshold 0.6, so topic should be kept
    assert matched == ["topic_abc"]


def test_low_confidence_match_is_dropped_below_threshold():
    """
    Verify that topic matches with confidence below threshold are rejected.

    When TopicExtractor._llm_match_topics() receives an LLM result with
    confidence < topic_match_confidence_threshold, the matching topic ID
    should be excluded from the returned list, even if match=True.

    Args:
        None - uses AsyncMock LLM provider with confidence=0.3 and threshold=0.6.

    Raises:
        AssertionError: If the matched topics list contains any topics
            (indicates threshold filter failed to reject the low-confidence match).

    Example:
        >>> extractor = TopicExtractor(
        ...     llm_provider=_match_llm(0.3), topic_match_confidence_threshold=0.6
        ... )
        >>> matched = asyncio.run(
        ...     extractor._llm_match_topics(episode=episode, existing_topics=[topic])
        ... )
        >>> assert matched == []
    """
    extractor = TopicExtractor(llm_provider=_match_llm(0.3), topic_match_confidence_threshold=0.6)
    matched = asyncio.run(
        extractor._llm_match_topics(episode=_episode(), existing_topics=[_topic()])
    )
    # Confidence 0.3 below threshold 0.6, so topic should be rejected
    assert matched == []


def test_missing_confidence_defaults_to_kept():
    """
    Verify that topic matches without a confidence field default to accepted.

    When TopicExtractor._llm_match_topics() receives an LLM result without a
    confidence field, it should treat the match as accepted (as if confidence
    was above threshold). This ensures graceful handling of LLM output variations.

    Args:
        None - uses AsyncMock LLM provider without confidence in response, threshold=0.6.

    Raises:
        AssertionError: If the matched topics list does not contain "topic_abc"
            (indicates default-to-accepted behavior is not implemented).

    Example:
        >>> provider = AsyncMock()
        >>> provider.generate = AsyncMock(return_value=json.dumps({
        ...     "results": [{"topic_id": "topic_1", "match": True}]
        ... }))
        >>> extractor = TopicExtractor(llm_provider=provider, topic_match_confidence_threshold=0.6)
        >>> matched = asyncio.run(
        ...     extractor._llm_match_topics(episode=episode, existing_topics=[topic])
        ... )
        >>> assert matched == ["topic_abc"]
    """
    provider = AsyncMock()
    provider.generate = AsyncMock(
        return_value=json.dumps({"results": [{"topic_id": "topic_1", "match": True}]})
    )
    extractor = TopicExtractor(llm_provider=provider, topic_match_confidence_threshold=0.6)
    matched = asyncio.run(
        extractor._llm_match_topics(episode=_episode(), existing_topics=[_topic()])
    )
    # Missing confidence field defaults to kept (no rejection filter applied)
    assert matched == ["topic_abc"]
