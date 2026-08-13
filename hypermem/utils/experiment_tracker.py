"""Weights & Biases experiment tracking, wired to hypermem/config/schema.py.

wandb is an optional dependency: the import is local to `experiment_run` so that
local-only usage (cfg.logging.wandb_enabled == False, the default) never requires
the `wandb` package to be installed at all.
"""

from __future__ import annotations

import contextlib
import dataclasses
import subprocess
from collections.abc import Iterator
from typing import Any

from hypermem.utils.logger import get_logger

logger = get_logger(__name__)


def _config_to_dict(cfg: Any) -> Any:
    """Best-effort conversion of a config object to a plain dict for wandb.config.

    Supports OmegaConf DictConfig, stdlib dataclasses, and plain dicts. Falls back
    to the object itself if none of those apply (wandb.init tolerates dict-likes).
    """
    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(cfg, DictConfig):
            return OmegaConf.to_container(cfg, resolve=True)
    except ImportError:
        pass

    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        return dataclasses.asdict(cfg)

    return cfg


def _git_metadata() -> dict[str, str | None]:
    """Capture the current git commit SHA and branch name.

    Returns:
        {"commit_sha": ..., "branch": ...}, with both values set to None if the
        working directory is not inside a git repository (or git is unavailable).
    """
    metadata: dict[str, str | None] = {"commit_sha": None, "branch": None}

    try:
        metadata["commit_sha"] = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        metadata["branch"] = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        # Not a git repo, git not installed, or detached/unborn HEAD: fall back
        # to None rather than failing the run.
        logger.warning("Could not determine git metadata; continuing without it.")

    return metadata


@contextlib.contextmanager
def experiment_run(cfg: Any) -> Iterator[Any]:
    """Open a wandb run for the duration of the `with` block.

    Only calls `wandb.init()` when `cfg.logging.wandb_enabled` is True. Logs the
    full config as `wandb.config` and the git commit/branch as tags. Always closes
    the run (`wandb.finish()`) on exit, including on exception.

    Args:
        cfg: A HyperMemConfig-shaped config exposing `cfg.logging.wandb_enabled`,
            `cfg.logging.wandb_project`, `cfg.logging.wandb_entity`, and
            `cfg.experiment.experiment_name`.

    Yields:
        The active `wandb.Run`, or None if tracking is disabled.
    """
    log_cfg = cfg.logging
    wandb_enabled = bool(getattr(log_cfg, "wandb_enabled", False))

    if not wandb_enabled:
        yield None
        return

    import wandb  # Lazy import: keep wandb out of the local-only dependency path.

    git_meta = _git_metadata()
    tags = [
        f"commit:{git_meta['commit_sha'][:8]}" if git_meta["commit_sha"] else "commit:unknown",
        f"branch:{git_meta['branch']}" if git_meta["branch"] else "branch:unknown",
    ]

    run = wandb.init(
        project=getattr(log_cfg, "wandb_project", "hypermem"),
        entity=getattr(log_cfg, "wandb_entity", None),
        name=getattr(cfg.experiment, "experiment_name", None),
        config=_config_to_dict(cfg),
        tags=tags,
    )

    try:
        yield run
    finally:
        run.finish()
