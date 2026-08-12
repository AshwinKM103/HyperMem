"""Precondition check for ADR 0004 G5: `summary` must be an LLM-generated short field,
not a truncation of `episode_description`, before reranking is switched to use it."""

import asyncio
import json
from datetime import datetime
from unittest.mock import AsyncMock

from hypermem.extractors.conv_episode_extractor import ConvEpisodeExtractor
from hypermem.types import Episode, RawDataType


def _episode() -> Episode:
    return Episode(
        event_id="ep-1",
        user_id_list=["u1"],
        original_data=[{"text": "hi"}],
        timestamp=datetime(2026, 1, 1),
        summary="(pending)",
        type=RawDataType.CONVERSATION,
    )


def test_summary_uses_llm_provided_short_field_when_present():
    provider = AsyncMock()
    provider.generate = AsyncMock(
        return_value=json.dumps(
            {
                "title": "Marathon prep",
                "content": "A very long episode description " * 20,
                "summary": "Short LLM-written summary of the episode.",
            }
        )
    )
    extractor = ConvEpisodeExtractor(llm_provider=provider)

    episode = asyncio.run(extractor._generate_episode_memory(_episode(), [{"text": "hi"}]))

    assert episode.summary == "Short LLM-written summary of the episode."
    assert episode.summary != episode.episode_description
    assert not episode.episode_description.startswith(episode.summary[:-3])


def test_summary_falls_back_to_truncation_only_if_llm_omits_it():
    provider = AsyncMock()
    provider.generate = AsyncMock(
        return_value=json.dumps({"title": "Marathon prep", "content": "content text"})
    )
    extractor = ConvEpisodeExtractor(llm_provider=provider)

    episode = asyncio.run(extractor._generate_episode_memory(_episode(), [{"text": "hi"}]))

    assert episode.summary == "content text"[:200] + "..."
