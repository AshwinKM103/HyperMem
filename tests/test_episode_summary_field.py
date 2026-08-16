"""
Regression tests for ConvEpisodeExtractor summary field generation.

This module ensures that ConvEpisodeExtractor correctly uses LLM-generated
summaries and only falls back to truncation when the LLM omits the summary field.

Key test cases:
    - test_summary_uses_llm_provided_short_field_when_present: Verify LLM-generated summary is used
    - test_summary_falls_back_to_truncation_only_if_llm_omits_it: Verify truncation fallback behavior

See also:
    hypermem.extractors.conv_episode_extractor.ConvEpisodeExtractor: The class under test
"""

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
    """
    Verify that ConvEpisodeExtractor uses the LLM-provided summary field.

    When the LLM provider returns a dedicated summary field in its JSON response,
    _generate_episode_memory() should use that summary directly rather than
    truncating the longer episode_description. This ensures efficient token usage
    in downstream reranking operations.

    Args:
        None - uses AsyncMock to simulate LLM provider with summary field.

    Raises:
        AssertionError: If summary equals episode_description, or if episode_description
            starts with the summary text (indicating truncation was used instead of
            the provided field).

    Example:
        >>> provider = AsyncMock()
        >>> provider.generate = AsyncMock(return_value=json.dumps({
        ...     "title": "Topic",
        ...     "content": "Long description...",
        ...     "summary": "Short summary"
        ... }))
        >>> extractor = ConvEpisodeExtractor(llm_provider=provider)
        >>> episode = asyncio.run(extractor._generate_episode_memory(...))
        >>> assert episode.summary == "Short summary"
    """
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

    # When LLM provides summary, it must be used as-is (not truncated from content)
    assert episode.summary == "Short LLM-written summary of the episode."
    assert episode.summary != episode.episode_description
    assert not episode.episode_description.startswith(episode.summary[:-3])


def test_summary_falls_back_to_truncation_only_if_llm_omits_it():
    """
    Verify that ConvEpisodeExtractor falls back to truncation when summary is missing.

    If the LLM provider returns JSON without a summary field, _generate_episode_memory()
    should fall back to truncating the content field to 200 characters plus ellipsis.
    This ensures graceful degradation when the LLM output is incomplete.

    Args:
        None - uses AsyncMock to simulate LLM provider without summary field.

    Raises:
        AssertionError: If summary does not match the expected truncation of content
            (first 200 characters followed by "...").

    Example:
        >>> provider = AsyncMock()
        >>> provider.generate = AsyncMock(return_value=json.dumps({
        ...     "title": "Topic",
        ...     "content": "Long text..."
        ... }))
        >>> extractor = ConvEpisodeExtractor(llm_provider=provider)
        >>> episode = asyncio.run(extractor._generate_episode_memory(...))
        >>> assert episode.summary == "Long text..."[:200] + "..."
    """
    provider = AsyncMock()
    provider.generate = AsyncMock(
        return_value=json.dumps({"title": "Marathon prep", "content": "content text"})
    )
    extractor = ConvEpisodeExtractor(llm_provider=provider)

    episode = asyncio.run(extractor._generate_episode_memory(_episode(), [{"text": "hi"}]))

    # Only truncate content when LLM omits the summary field
    assert episode.summary == "content text"[:200] + "..."
