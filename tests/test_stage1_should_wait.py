"""
Regression tests for should_wait signal in stage1 buffer control flow.

This module ensures that episode_extraction_from_conversation correctly handles
the should_wait signal from extractors, buffering data when should_wait=True
and logging non-boundary reasons when should_wait=False.

Key test cases:
    - test_should_wait_true_buffers_without_warning: Verify buffering occurs when should_wait=True
    - test_should_wait_false_with_none_episode_logs_non_boundary_reason: Verify logging when should_wait=False
    - test_missing_status_result_defaults_to_waiting: Verify default behavior when StatusResult is None

See also:
    hypermem.main.stage1_memory_extraction.episode_extraction_from_conversation: The function being tested
    hypermem.extractors.conv_episode_extractor.StatusResult: The status result class
"""

import asyncio
from unittest.mock import AsyncMock

from hypermem.extractors.conv_episode_extractor import StatusResult
from hypermem.extractors.episode_extractor import RawData
from hypermem.main.stage1_memory_extraction import episode_extraction_from_conversation


def _raw_data(idx: int) -> RawData:
    return RawData(
        content={
            "speaker_id": "u1",
            "text": f"message {idx}",
            "timestamp": "2026-01-01T00:00:00",
        },
        data_id=f"raw-{idx}",
    )


def _run(raw_data_list, extractor):
    """
    Helper function to run episode extraction with test data.

    Executes episode_extraction_from_conversation in an event loop with
    the provided raw data and extractor mock.

    Args:
        raw_data_list: List of RawData objects to process.
        extractor: Episode extractor (typically AsyncMock for testing).

    Returns:
        Result from episode_extraction_from_conversation.
    """
    return asyncio.run(
        episode_extraction_from_conversation(
            raw_data_list=raw_data_list,
            episode_extractor=extractor,
            smart_mask=False,
            conv_id="conv-test",
        )
    )


def test_should_wait_true_buffers_without_warning(capsys):
    """
    Verify that should_wait=True buffers data without logging warnings.

    When the extractor returns should_wait=True, the buffer should accumulate
    data without logging non-boundary messages. This allows the extractor to
    wait for more data before forming an episode boundary.

    Args:
        capsys: Pytest fixture to capture stdout/stderr for assertion.

    Raises:
        AssertionError: If "should_wait=False" appears in output, indicating
            should_wait=False was logged when should_wait=True.

    Example:
        >>> extractor = AsyncMock()
        >>> extractor.extract_episode = AsyncMock(return_value=(None, StatusResult(should_wait=True)))
        >>> _run(raw_data_list, extractor)
        >>> assert "should_wait=False" not in capsys.readouterr().out
    """
    raw_data_list = [_raw_data(i) for i in range(4)]
    extractor = AsyncMock()
    extractor.extract_episode = AsyncMock(return_value=(None, StatusResult(should_wait=True)))
    extractor._data_process = lambda rd: rd.content

    _run(raw_data_list, extractor)

    assert "should_wait=False" not in capsys.readouterr().out


def test_should_wait_false_with_none_episode_logs_non_boundary_reason(capsys):
    """
    Verify that should_wait=False logs non-boundary reason.

    When the extractor returns should_wait=False with no episode (None),
    the system should log that this was a non-boundary decision. This helps
    with debugging why certain message sequences don't form episode boundaries.

    Args:
        capsys: Pytest fixture to capture stdout/stderr for assertion.

    Raises:
        AssertionError: If "should_wait=False" does not appear in output,
            indicating the non-boundary reason was not logged.

    Example:
        >>> extractor = AsyncMock()
        >>> extractor.extract_episode = AsyncMock(return_value=(None, StatusResult(should_wait=False)))
        >>> _run(raw_data_list, extractor)
        >>> assert "should_wait=False" in capsys.readouterr().out
    """
    raw_data_list = [_raw_data(i) for i in range(4)]
    extractor = AsyncMock()
    extractor.extract_episode = AsyncMock(return_value=(None, StatusResult(should_wait=False)))
    extractor._data_process = lambda rd: rd.content

    _run(raw_data_list, extractor)

    assert "should_wait=False" in capsys.readouterr().out


def test_missing_status_result_defaults_to_waiting():
    """
    Verify that missing StatusResult defaults to waiting behavior.

    When an extractor returns None for StatusResult (missing status information),
    the system should default to waiting rather than raising an error. This
    ensures backward compatibility with extractors that don't return status.

    Raises:
        AssertionError: If result is not a list, indicating unexpected
            behavior from episode extraction.

    Example:
        >>> extractor = AsyncMock()
        >>> extractor.extract_episode = AsyncMock(return_value=(None, None))
        >>> result = _run(raw_data_list, extractor)
        >>> assert isinstance(result, list)
    """
    raw_data_list = [_raw_data(i) for i in range(4)]
    extractor = AsyncMock()
    extractor.extract_episode = AsyncMock(return_value=(None, None))
    extractor._data_process = lambda rd: rd.content

    # Critical: Must handle None StatusResult without raising
    result = _run(raw_data_list, extractor)
    assert isinstance(result, list)
