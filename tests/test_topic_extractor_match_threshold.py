"""Regression tests for ADR 0004 G2: confidence-threshold gate on topic matching."""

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
    extractor = TopicExtractor(llm_provider=_match_llm(0.9), topic_match_confidence_threshold=0.6)
    matched = asyncio.run(
        extractor._llm_match_topics(episode=_episode(), existing_topics=[_topic()])
    )
    assert matched == ["topic_abc"]


def test_low_confidence_match_is_dropped_below_threshold():
    extractor = TopicExtractor(llm_provider=_match_llm(0.3), topic_match_confidence_threshold=0.6)
    matched = asyncio.run(
        extractor._llm_match_topics(episode=_episode(), existing_topics=[_topic()])
    )
    assert matched == []


def test_missing_confidence_defaults_to_kept():
    provider = AsyncMock()
    provider.generate = AsyncMock(
        return_value=json.dumps({"results": [{"topic_id": "topic_1", "match": True}]})
    )
    extractor = TopicExtractor(llm_provider=provider, topic_match_confidence_threshold=0.6)
    matched = asyncio.run(
        extractor._llm_match_topics(episode=_episode(), existing_topics=[_topic()])
    )
    assert matched == ["topic_abc"]
