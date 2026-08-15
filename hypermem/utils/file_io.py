"""File I/O helpers for HyperMem.

Consolidates the "load JSON with a safe fallback" and "write JSON atomically" patterns used
across the pipeline stages when reading/writing cached extraction results, indexes, and
evaluation artifacts.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Optional


def safe_json_load(path: Path, default: Any = None) -> Any:
    """Load a JSON file, returning ``default`` if it is missing or unreadable.

    Args:
        path: Path to the JSON file.
        default: Value returned if the file does not exist or fails to parse.

    Returns:
        The parsed JSON contents, or ``default``.
    """
    try:
        if not path.exists():
            return default
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default


def atomic_json_save(data: Any, path: Path, indent: int = 2) -> None:
    """Write ``data`` to ``path`` as JSON atomically.

    Writes to a temporary file in the same directory as ``path`` and then renames it into
    place, so readers never observe a partially-written file.

    Args:
        data: JSON-serializable data to write.
        path: Destination file path. Parent directories are created if needed.
        indent: Indentation passed to ``json.dump``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            delete=False,
            suffix=".tmp",
            encoding="utf-8",
        ) as tmp:
            json.dump(data, tmp, indent=indent, ensure_ascii=False)
            tmp.flush()
            tmp_path = Path(tmp.name)

        tmp_path.replace(path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
        raise
