"""Wandb run lifecycle as a context manager, used by hypermem/main/train.py.

wandb is an optional dependency (see HyperMem/requirements.txt: "Install with: pip install
-e .[tracking]"); this module degrades gracefully to a no-op when it is not installed or
cfg.wandb.enabled is false, rather than making it a hard requirement of the pipeline runner.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from typing import Any

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

try:
    import wandb
except ImportError:  # pragma: no cover - exercised when the optional extra isn't installed
    wandb = None  # type: ignore[assignment]


@contextlib.contextmanager
def experiment_run(cfg: DictConfig) -> Iterator[Any]:
    """Open a wandb run for the duration of the `with` block, always closing it on exit.

    Yields the active wandb run object, or None when tracking is disabled or unavailable.
    """
    wandb_cfg = cfg.get("wandb", {})
    use_wandb = bool(wandb_cfg.get("enabled", False))

    if use_wandb and wandb is None:
        logger.warning(
            "wandb.enabled=true but the wandb package is not installed; "
            "continuing without experiment tracking."
        )
        use_wandb = False

    run = None
    if use_wandb:
        run = wandb.init(
            project=wandb_cfg.get("project", "hypermem"),
            entity=wandb_cfg.get("entity", None),
            name=cfg.get("experiment_name", None),
            mode=wandb_cfg.get("mode", "online"),
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    try:
        yield run
    finally:
        if run is not None:
            run.finish()
