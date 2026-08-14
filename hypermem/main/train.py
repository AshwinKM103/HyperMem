#!/usr/bin/env python3
"""Hydra-driven experiment-runner entry point for the HyperMem Phase 1 pipeline.

Usage:
    python hypermem/main/train.py experiment=ablation1 stage3.rerank_type=ada
    python hypermem/main/train.py experiment=baseline --dry-run

Composes config via Hydra (hypermem/config/config.yaml + hypermem/config/experiment/*.yaml),
configures logging, opens (and always closes) a wandb run, then delegates stage execution to
PipelineRunner, which shells out to the existing hypermem/main/stage1..6_*.py scripts — those
scripts are not imported or modified here.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from hypermem.pipeline.experiment_context import experiment_run
from hypermem.pipeline.logging_utils import configure_logging
from hypermem.pipeline.runner import PipelineRunner, PipelineStageError

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(cfg: DictConfig) -> None:
    configure_logging(cfg)

    runner: PipelineRunner | None = None
    try:
        with experiment_run(cfg):
            if bool(cfg.get("dry_run", False)):
                logger.info("Dry run requested: config composed successfully, no stages run.")
                logger.info("experiment_name=%s", cfg.get("experiment_name"))
                return

            runner = PipelineRunner(cfg)
            results = runner.run()
            for result in results:
                logger.info(
                    "Stage %d (%s): success=%s metrics=%s",
                    result.stage_num,
                    result.stage_name,
                    result.success,
                    result.metrics,
                )
    except PipelineStageError:
        logger.exception("Pipeline stage failed; rolling back")
        if runner is not None:
            runner.rollback_last_stage()
        raise
    except Exception:
        logger.exception("Pipeline run failed")
        raise


def _inject_dry_run_flag() -> None:
    """Translate a bare `--dry-run` flag into the Hydra override `dry_run=true`.

    Hydra's CLI only understands `key=value` overrides, not bare flags, so this rewrites
    sys.argv before @hydra.main parses it — keeping `--dry-run` usable as documented above.
    """
    if "--dry-run" in sys.argv:
        sys.argv.remove("--dry-run")
        sys.argv.append("dry_run=true")


if __name__ == "__main__":
    _inject_dry_run_flag()
    main()
