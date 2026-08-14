"""Regression tests for CheckpointManager success-awareness (Phase 4 review blocker #2)."""

from __future__ import annotations

from pathlib import Path

from hypermem.pipeline.checkpoint_manager import CheckpointManager


def test_latest_completed_stage_returns_none_when_only_checkpoint_failed(
    tmp_path: Path,
) -> None:
    manager = CheckpointManager(tmp_path / ".checkpoints")
    manager.save(1, {"stage_num": 1, "success": False, "error": "boom"})

    assert manager.latest_completed_stage() is None


def test_latest_completed_stage_returns_highest_successful_stage(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path / ".checkpoints")
    manager.save(1, {"stage_num": 1, "success": True})
    manager.save(2, {"stage_num": 2, "success": True})
    manager.save(3, {"stage_num": 3, "success": False, "error": "boom"})

    assert manager.latest_completed_stage() == 2


def test_latest_completed_stage_none_when_no_checkpoints(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path / ".checkpoints")

    assert manager.latest_completed_stage() is None


def test_load_checkpoint_require_success_filters_failed(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path / ".checkpoints")
    manager.save(1, {"stage_num": 1, "success": False, "error": "boom"})

    assert manager.load(1) is not None
    assert manager.load(1, require_success=True) is None


def test_load_checkpoint_require_success_returns_successful(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path / ".checkpoints")
    manager.save(1, {"stage_num": 1, "success": True})

    loaded = manager.load(1, require_success=True)
    assert loaded is not None
    assert loaded["success"] is True
