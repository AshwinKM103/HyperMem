"""
Regression tests for CheckpointManager success-awareness functionality.

This module contains regression tests ensuring that CheckpointManager correctly
tracks successful vs. failed checkpoints and only returns completed stages.

Key test cases:
    - test_latest_completed_stage_returns_none_when_only_checkpoint_failed: Verify failed stages are ignored
    - test_latest_completed_stage_returns_highest_successful_stage: Verify correct stage selection with multiple checkpoints
    - test_latest_completed_stage_none_when_no_checkpoints: Verify empty state handling
    - test_load_checkpoint_require_success_filters_failed: Verify filtering by success flag
    - test_load_checkpoint_require_success_returns_successful: Verify successful checkpoint loading

See also:
    hypermem.pipeline.checkpoint_manager.CheckpointManager: The class under test
"""

from __future__ import annotations

from pathlib import Path

from hypermem.pipeline.checkpoint_manager import CheckpointManager


def test_latest_completed_stage_returns_none_when_only_checkpoint_failed(
    tmp_path: Path,
) -> None:
    """
    Verify that failed checkpoints are not considered completed stages.

    A stage with success=False should be ignored by latest_completed_stage(),
    ensuring the resume mechanism does not skip past unfinished work.

    Args:
        tmp_path: Temporary directory fixture from pytest, used to create a
            unique checkpoint directory for this test case.

    Raises:
        AssertionError: If latest_completed_stage() returns non-None despite
            only failed checkpoints being present (indicates success-awareness bug).

    Example:
        >>> manager = CheckpointManager(Path(".checkpoints"))
        >>> manager.save(1, {"stage_num": 1, "success": False, "error": "boom"})
        >>> assert manager.latest_completed_stage() is None
    """
    manager = CheckpointManager(tmp_path / ".checkpoints")
    # Save a failed checkpoint—this should NOT count as a completed stage
    manager.save(1, {"stage_num": 1, "success": False, "error": "boom"})

    assert manager.latest_completed_stage() is None


def test_latest_completed_stage_returns_highest_successful_stage(tmp_path: Path) -> None:
    """
    Verify that latest_completed_stage() returns the highest successful stage.

    When multiple successful and failed checkpoints exist, only successful stages
    should be considered. The function must return the highest stage number among
    successful checkpoints, not just any successful checkpoint.

    Args:
        tmp_path: Temporary directory fixture from pytest, used to create a
            unique checkpoint directory for this test case.

    Raises:
        AssertionError: If latest_completed_stage() does not return 2 (the highest
            successful stage), or if it returns 3 (the failed stage).

    Example:
        >>> manager = CheckpointManager(Path(".checkpoints"))
        >>> manager.save(1, {"stage_num": 1, "success": True})
        >>> manager.save(2, {"stage_num": 2, "success": True})
        >>> manager.save(3, {"stage_num": 3, "success": False, "error": "boom"})
        >>> assert manager.latest_completed_stage() == 2
    """
    manager = CheckpointManager(tmp_path / ".checkpoints")
    manager.save(1, {"stage_num": 1, "success": True})
    manager.save(2, {"stage_num": 2, "success": True})
    # Critical test: failed stage (3) should NOT be returned even though it's saved
    manager.save(3, {"stage_num": 3, "success": False, "error": "boom"})

    assert manager.latest_completed_stage() == 2


def test_latest_completed_stage_none_when_no_checkpoints(tmp_path: Path) -> None:
    """
    Verify that latest_completed_stage() returns None for empty checkpoint store.

    An empty checkpoint directory should result in None, indicating no stages
    have been completed. This is the correct initialization behavior for a
    new pipeline run.

    Args:
        tmp_path: Temporary directory fixture from pytest, used to create a
            unique checkpoint directory for this test case.

    Raises:
        AssertionError: If latest_completed_stage() returns any value other than
            None when no checkpoints exist.

    Example:
        >>> manager = CheckpointManager(Path(".checkpoints"))
        >>> assert manager.latest_completed_stage() is None
    """
    manager = CheckpointManager(tmp_path / ".checkpoints")

    assert manager.latest_completed_stage() is None


def test_load_checkpoint_require_success_filters_failed(tmp_path: Path) -> None:
    """
    Verify that load(require_success=True) filters out failed checkpoints.

    The load() method has two behaviors:
    - load(stage_id): Returns the checkpoint data regardless of success flag
    - load(stage_id, require_success=True): Returns checkpoint only if success=True

    This test verifies that the require_success flag correctly filters failed
    checkpoints while still returning all checkpoints without the flag.

    Args:
        tmp_path: Temporary directory fixture from pytest, used to create a
            unique checkpoint directory for this test case.

    Raises:
        AssertionError: If load(1) returns None (checkpoint data should exist)
            or if load(1, require_success=True) returns non-None (should filter
            out failed checkpoints).

    Example:
        >>> manager = CheckpointManager(Path(".checkpoints"))
        >>> manager.save(1, {"stage_num": 1, "success": False, "error": "boom"})
        >>> assert manager.load(1) is not None  # Raw checkpoint exists
        >>> assert manager.load(1, require_success=True) is None  # Filtered out
    """
    manager = CheckpointManager(tmp_path / ".checkpoints")
    manager.save(1, {"stage_num": 1, "success": False, "error": "boom"})

    assert manager.load(1) is not None
    assert manager.load(1, require_success=True) is None


def test_load_checkpoint_require_success_returns_successful(tmp_path: Path) -> None:
    """
    Verify that load(require_success=True) returns successful checkpoints.

    When a checkpoint is saved with success=True, load(require_success=True)
    should return the checkpoint data intact. This verifies the inverse of
    the failed checkpoint filtering test.

    Args:
        tmp_path: Temporary directory fixture from pytest, used to create a
            unique checkpoint directory for this test case.

    Raises:
        AssertionError: If loaded checkpoint is None, or if the success flag
            in the loaded checkpoint is not True.

    Example:
        >>> manager = CheckpointManager(Path(".checkpoints"))
        >>> manager.save(1, {"stage_num": 1, "success": True})
        >>> loaded = manager.load(1, require_success=True)
        >>> assert loaded is not None
        >>> assert loaded["success"] is True
    """
    manager = CheckpointManager(tmp_path / ".checkpoints")
    manager.save(1, {"stage_num": 1, "success": True})

    loaded = manager.load(1, require_success=True)
    assert loaded is not None
    assert loaded["success"] is True
