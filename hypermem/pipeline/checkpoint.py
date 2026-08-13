"""JSON-based checkpoint persistence for the HyperMem stage pipeline.

Checkpoints never pickle: they record which stage ran, when, against which
config, and where its output artifacts live on disk — not model/tensor state —
so JSON plus path references is sufficient and stays readable across
environments (see repo storage-invariant rule on pickle).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Checkpoint:
    """Record of a single completed pipeline stage.

    Attributes:
        stage_name: Human-readable stage identifier, e.g. "hypergraph_index".
        stage_num: Numeric stage index (1-6), matching hypermem/main/stageN_*.py.
        timestamp: ISO-8601 timestamp of when the checkpoint was saved.
        config_hash: Hash of the config used to produce this stage's output, so a
            later run can detect a config drift and refuse to skip the stage.
        artifact_paths: Paths to the stage's output artifacts (e.g. episodes dir,
            bm25 index dir), relative or absolute strings.
        metadata: Free-form extra data (e.g. record counts, elapsed seconds).
    """

    stage_name: str
    stage_num: int
    timestamp: str
    config_hash: str
    artifact_paths: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def _checkpoint_path(ckpt_dir: Path, stage_num: int) -> Path:
    return Path(ckpt_dir) / f"stage_{stage_num}.json"


def save_checkpoint(ckpt: Checkpoint, ckpt_dir: Path) -> Path:
    """Serialize a Checkpoint to JSON under ckpt_dir/stage_<stage_num>.json.

    Args:
        ckpt: The checkpoint to persist.
        ckpt_dir: Directory to write into; created if it does not exist.

    Returns:
        The path the checkpoint was written to.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    path = _checkpoint_path(ckpt_dir, ckpt.stage_num)
    with path.open("w", encoding="utf-8") as f:
        json.dump(asdict(ckpt), f, indent=2, default=str)

    return path


def load_checkpoint(ckpt_dir: Path, stage_num: int) -> Checkpoint:
    """Load a previously saved Checkpoint for the given stage.

    Args:
        ckpt_dir: Directory checkpoints were saved into.
        stage_num: Stage index to load.

    Returns:
        The deserialized Checkpoint.

    Raises:
        FileNotFoundError: If no checkpoint exists for stage_num in ckpt_dir.
    """
    path = _checkpoint_path(Path(ckpt_dir), stage_num)
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint found for stage {stage_num} at {path}")

    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    return Checkpoint(**data)
