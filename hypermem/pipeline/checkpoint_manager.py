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
    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, stage_num: int) -> Path:
        return self.checkpoint_dir / f"stage_{stage_num}.json"

    def save(self, stage_num: int, payload: dict[str, Any]) -> Path:
        path = self._path(stage_num)
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        logger.info("Saved checkpoint for stage %d -> %s", stage_num, path)
        return path

    def load(self, stage_num: int) -> dict[str, Any] | None:
        path = self._path(stage_num)
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as f:
            data: dict[str, Any] = json.load(f)
        return data

    def delete(self, stage_num: int) -> None:
        path = self._path(stage_num)
        if path.exists():
            path.unlink()
            logger.info("Deleted checkpoint for stage %d", stage_num)

    def list_checkpoints(self) -> list[int]:
        stage_nums: list[int] = []
        for path in self.checkpoint_dir.glob("stage_*.json"):
            try:
                stage_nums.append(int(path.stem.split("_")[1]))
            except (IndexError, ValueError):
                continue
        return sorted(stage_nums)

    def latest_completed_stage(self) -> int | None:
        stages = self.list_checkpoints()
        return stages[-1] if stages else None
