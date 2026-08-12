"""Regression tests for ADR 0004 G3: should_wait wired into stage1's buffer control flow."""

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
    return asyncio.run(
        episode_extraction_from_conversation(
            raw_data_list=raw_data_list,
            episode_extractor=extractor,
            smart_mask=False,
            conv_id="conv-test",
        )
    )


def test_should_wait_true_buffers_without_warning(capsys):
    raw_data_list = [_raw_data(i) for i in range(4)]
    extractor = AsyncMock()
    extractor.extract_episode = AsyncMock(return_value=(None, StatusResult(should_wait=True)))
    extractor._data_process = lambda rd: rd.content

    _run(raw_data_list, extractor)

    assert "should_wait=False" not in capsys.readouterr().out


def test_should_wait_false_with_none_episode_logs_non_boundary_reason(capsys):
    raw_data_list = [_raw_data(i) for i in range(4)]
    extractor = AsyncMock()
    extractor.extract_episode = AsyncMock(return_value=(None, StatusResult(should_wait=False)))
    extractor._data_process = lambda rd: rd.content

    _run(raw_data_list, extractor)

    assert "should_wait=False" in capsys.readouterr().out


def test_missing_status_result_defaults_to_waiting():
    raw_data_list = [_raw_data(i) for i in range(4)]
    extractor = AsyncMock()
    extractor.extract_episode = AsyncMock(return_value=(None, None))
    extractor._data_process = lambda rd: rd.content

    # Should not raise despite status_result being None.
    result = _run(raw_data_list, extractor)
    assert isinstance(result, list)
