"""Per-stage checkpoint persistence for PipelineRunner.

Checkpoints are plain JSON under `<experiment_dir>/.checkpoints/stage_<n>.json` — one file per
completed stage, holding the StageResult payload. No pickle: this is metadata, not model state,
and it must stay readable across environments (see repo storage-invariant rule on pickle).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manages per-stage checkpoint persistence.

    Saves and loads stage results as JSON files in a checkpoint directory.
    One file per stage: `.checkpoints/stage_<n>.json`.

    Attributes:
        checkpoint_dir: Directory for storing checkpoint files.
    """

    def __init__(self, checkpoint_dir: Path) -> None:
        """Initialize checkpoint manager.

        Creates checkpoint directory if it does not exist.

        Args:
            checkpoint_dir: Path to checkpoint directory.
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, stage_num: int) -> Path:
        """Get the checkpoint file path for a stage.

        Args:
            stage_num: Stage number (1-6).

        Returns:
            Path to stage checkpoint file.
        """
        return self.checkpoint_dir / f"stage_{stage_num}.json"

    def save(self, stage_num: int, payload: dict[str, Any]) -> Path:
        """Save stage result as checkpoint.

        Args:
            stage_num: Stage number to checkpoint.
            payload: Stage result dict to save.

        Returns:
            Path to saved checkpoint file.
        """
        path = self._path(stage_num)
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        logger.info("Saved checkpoint for stage %d -> %s", stage_num, path)
        return path

    def load(self, stage_num: int) -> dict[str, Any] | None:
        """Load stage checkpoint.

        Args:
            stage_num: Stage number to load.

        Returns:
            Checkpoint dict if file exists, None otherwise.
        """
        path = self._path(stage_num)
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as f:
            data: dict[str, Any] = json.load(f)
        return data

    def delete(self, stage_num: int) -> None:
        """Delete stage checkpoint file.

        Args:
            stage_num: Stage number to delete.
        """
        path = self._path(stage_num)
        if path.exists():
            path.unlink()
            logger.info("Deleted checkpoint for stage %d", stage_num)

    def list_checkpoints(self) -> list[int]:
        """List all stage numbers with saved checkpoints.

        Returns:
            Sorted list of stage numbers (1-6) that have checkpoints.
        """
        stage_nums: list[int] = []
        for path in self.checkpoint_dir.glob("stage_*.json"):
            try:
                stage_nums.append(int(path.stem.split("_")[1]))
            except (IndexError, ValueError):
                continue
        return sorted(stage_nums)

    def latest_completed_stage(self) -> int | None:
        """Get the highest completed stage number.

        Returns:
            Latest stage number with a checkpoint, or None if no checkpoints exist.
        """
        stages = self.list_checkpoints()
        return stages[-1] if stages else None
