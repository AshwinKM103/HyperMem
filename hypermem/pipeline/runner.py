"""PipelineRunner: orchestrates hypermem/main/stage1..6_*.py as subprocesses.

Stage scripts are never imported or modified — they read config exclusively from
`hypermem.config.ExperimentConfig`, which itself reads `HYPERMEM_*` environment variables at
import time (see hypermem/config.py). PipelineRunner's job is to translate the Hydra `cfg` tree
into that same environment-variable surface before invoking each stage subprocess, so subprocess
runs and this process's own bookkeeping (checkpoints, metrics) resolve to the same experiment
directory.
"""

from __future__ import annotations

import importlib
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from hypermem.pipeline.checkpoint_manager import CheckpointManager
from hypermem.pipeline.metrics_tracker import MetricPhase, MetricsTracker, StageMetrics

logger = logging.getLogger(__name__)


class PipelineStageError(Exception):
    """Raised when a pipeline stage fails, so callers can trigger rollback.

    `PipelineRunner.run()` records the failed stage's checkpoint and halts, but does not
    itself perform rollback — callers (e.g. hypermem/main/train.py) catch this exception
    specifically and call `PipelineRunner.rollback_last_stage()` in response.
    """


_PIPELINE_DIR = Path(__file__).resolve().parent  # hypermem/pipeline/
_HYPERMEM_PKG_DIR = _PIPELINE_DIR.parent  # hypermem/
_STAGE_MAIN_DIR = _HYPERMEM_PKG_DIR / "main"
_PROJECT_ROOT = _HYPERMEM_PKG_DIR.parent  # HyperMem/ (script cwd, matches eval.py's convention)

STAGE_INFO: dict[int, dict[str, Any]] = {
    1: {
        "name": "memory_extraction",
        "script": "stage1_memory_extraction.py",
        "phase": MetricPhase.STAGE1_EXTRACTION,
    },
    2: {
        "name": "hypergraph_extraction",
        "script": "stage2_hypergraph_extraction.py",
        "phase": MetricPhase.STAGE2_HG_EXTRACTION,
    },
    3: {
        "name": "hypergraph_index",
        "script": "stage3_hypergraph_index.py",
        "phase": MetricPhase.STAGE3_INDEX,
    },
    4: {
        "name": "hypergraph_retrieval",
        "script": "stage4_hypergraph_retrieval.py",
        "phase": MetricPhase.STAGE4_RETRIEVAL,
    },
    5: {
        "name": "response",
        "script": "stage5_response.py",
        "phase": MetricPhase.STAGE5_RESPONSE,
    },
    6: {
        "name": "eval",
        "script": "stage6_eval.py",
        "phase": MetricPhase.STAGE6_EVAL,
    },
}


@dataclass
class StageResult:
    """Result of executing a single pipeline stage.

    Captures success/failure, timing, metrics collected, and artifact paths
    for bookkeeping and checkpoint management.

    Attributes:
        stage_num: Stage number (1-6).
        stage_name: Human-readable stage name (e.g., 'memory_extraction').
        success: True if stage completed successfully, False otherwise.
        metrics: Dict of collected metrics for the stage.
        artifact_paths: List of output artifact file paths.
        elapsed_seconds: Wall-clock time to execute the stage.
        error: Error message if stage failed (None on success).
    """
    stage_num: int
    stage_name: str
    success: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    artifact_paths: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    error: str | None = None


class PipelineRunner:
    """Orchestrates sequential execution of HyperMem pipeline stages.

    Manages stage environment setup, checkpoint save/load, metrics tracking,
    and subprocess invocation for stages 1-6. Translates Hydra config into
    environment variables for subprocess isolation.

    Attributes:
        cfg: Hydra DictConfig with experiment settings.
        checkpoint_manager: Manages checkpoint save/restore across stages.
        metrics_tracker: Collects and logs metrics for each stage.
    """

    def __init__(self, cfg: DictConfig) -> None:
        """Initialize pipeline runner.

        Args:
            cfg: Hydra DictConfig with experiment configuration.
        """
        self.cfg = cfg
        self._stage_env = self._build_stage_env(cfg)

        # Apply the same overrides to this process so the locally (re)imported
        # ExperimentConfig resolves to the identical experiment directory the
        # subprocess-invoked stages will use.
        os.environ.update(self._stage_env)
        self._experiment_config = self._reload_experiment_config()

        checkpoint_dir = self._experiment_config.experiment_dir() / ".checkpoints"
        self.checkpoint_manager = CheckpointManager(checkpoint_dir)

        use_wandb = bool(cfg.get("wandb", {}).get("enabled", False))
        self.metrics_tracker = MetricsTracker(
            experiment_id=self._experiment_config.experiment_name,
            config=self._experiment_config,
            use_wandb=use_wandb,
        )

        self._last_stage_run: int | None = None

    @staticmethod
    def _reload_experiment_config() -> Any:
        """(Re)import hypermem.config so its module-level env reads pick up overrides."""
        module_name = "hypermem.config"
        if module_name in sys.modules:
            module = importlib.reload(sys.modules[module_name])
        else:
            module = importlib.import_module(module_name)
        return module.ExperimentConfig

    @staticmethod
    def _build_stage_env(cfg: DictConfig) -> dict[str, str]:
        """Map Hydra config values onto the HYPERMEM_* vars hypermem/config.py reads.

        Only fields config.py actually consults via os.environ are forwarded here; other
        composed overrides (e.g. stage3.rerank_type, which config.py hardcodes rather than
        reading from the environment) remain visible in cfg/checkpoints for bookkeeping but
        do not change stage-script behavior, since stage scripts are not modified.
        """
        env: dict[str, str] = {}

        experiment_name = cfg.get("experiment_name")
        if experiment_name:
            env["HYPERMEM_EXPERIMENT_NAME"] = str(experiment_name)

        stage3_cfg = cfg.get("stage3", {})
        if "bm25_indexing_mode" in stage3_cfg:
            env["HYPERMEM_BM25_INDEXING_MODE"] = str(stage3_cfg["bm25_indexing_mode"])
        if "fuse_hyperedge_weights" in stage3_cfg:
            env["HYPERMEM_FUSE_HYPEREDGE_WEIGHTS"] = str(
                stage3_cfg["fuse_hyperedge_weights"]
            ).lower()
        if "use_reranker" in stage3_cfg:
            env["HYPERMEM_USE_RERANKER"] = str(stage3_cfg["use_reranker"]).lower()

        for cfg_key, env_name in (
            ("initial_candidates", "HYPERMEM_INITIAL_CANDIDATES"),
            ("topic_top_k", "HYPERMEM_TOPIC_TOP_K"),
            ("episode_top_k", "HYPERMEM_EPISODE_TOP_K"),
            ("fact_top_k", "HYPERMEM_FACT_TOP_K"),
        ):
            if cfg_key in stage3_cfg:
                env[env_name] = str(stage3_cfg[cfg_key])

        return env

    def enabled_stages(self) -> list[int]:
        stages_cfg = self.cfg.get("stages", {})
        return [
            stage_num
            for stage_num in sorted(STAGE_INFO)
            if bool(stages_cfg.get(f"stage{stage_num}", True))
        ]

    def run(self) -> list[StageResult]:
        results: list[StageResult] = []
        for stage_num in self.enabled_stages():
            result = self._run_stage(stage_num)
            results.append(result)
            self._save_checkpoint(stage_num, result)
            self._last_stage_run = stage_num
            if not result.success:
                logger.error(
                    "Stage %d (%s) failed; halting pipeline.", stage_num, result.stage_name
                )
                raise PipelineStageError(
                    f"Stage {stage_num} failed: {result.error}"
                )
        return results

    def _run_stage(self, stage_num: int) -> StageResult:
        info = STAGE_INFO[stage_num]
        script_path = _STAGE_MAIN_DIR / info["script"]
        logger.info("Running stage %d: %s (%s)", stage_num, info["name"], script_path)

        if not script_path.exists():
            result = StageResult(
                stage_num=stage_num,
                stage_name=info["name"],
                success=False,
                error=f"Stage script not found: {script_path}",
            )
            self._log_stage_metrics(info["phase"], result.metrics)
            return result

        start = time.time()
        env = os.environ.copy()
        env.update(self._stage_env)

        try:
            subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(_PROJECT_ROOT),
                env=env,
                check=True,
            )
            elapsed = time.time() - start
            result = StageResult(
                stage_num=stage_num,
                stage_name=info["name"],
                success=True,
                metrics={"elapsed_seconds": elapsed},
                artifact_paths=self._collect_artifact_paths(stage_num),
                elapsed_seconds=elapsed,
            )
        except subprocess.CalledProcessError as exc:
            elapsed = time.time() - start
            result = StageResult(
                stage_num=stage_num,
                stage_name=info["name"],
                success=False,
                metrics={"elapsed_seconds": elapsed},
                elapsed_seconds=elapsed,
                error=f"Stage script exited with code {exc.returncode}",
            )
        except OSError as exc:
            elapsed = time.time() - start
            result = StageResult(
                stage_num=stage_num,
                stage_name=info["name"],
                success=False,
                metrics={"elapsed_seconds": elapsed},
                elapsed_seconds=elapsed,
                error=str(exc),
            )

        self._log_stage_metrics(info["phase"], result.metrics)
        return result

    def _log_stage_metrics(self, phase: MetricPhase, scalar_metrics: dict[str, Any]) -> None:
        self.metrics_tracker.log_stage_metrics(
            StageMetrics(phase=phase, scalar_metrics=dict(scalar_metrics))
        )

    def _collect_artifact_paths(self, stage_num: int) -> list[str]:
        experiment_dir = self._experiment_config.experiment_dir()
        candidate_dirs: dict[int, list[Path]] = {
            1: [experiment_dir / "episodes"],
            2: [
                experiment_dir / "hypergraphs",
                experiment_dir / "facts",
                experiment_dir / "topics",
            ],
            3: [experiment_dir / "bm25_index", experiment_dir / "vectors"],
            4: [experiment_dir],
            5: [experiment_dir],
            6: [experiment_dir],
        }
        return [str(p) for p in candidate_dirs.get(stage_num, []) if p.exists()]

    def _save_checkpoint(self, stage_num: int, result: StageResult) -> None:
        payload = {
            "stage_num": result.stage_num,
            "stage_name": result.stage_name,
            "success": result.success,
            "metrics": result.metrics,
            "artifact_paths": result.artifact_paths,
            "elapsed_seconds": result.elapsed_seconds,
            "error": result.error,
        }
        self.checkpoint_manager.save(stage_num, payload)

    def rollback_last_stage(self) -> None:
        """Delete the checkpoint for the most recently attempted stage, restoring prior state."""
        if self._last_stage_run is None:
            logger.info("No stage has run yet; nothing to roll back.")
            return

        failed_stage = self._last_stage_run
        self.checkpoint_manager.delete(failed_stage)
        logger.warning("Rolled back checkpoint for stage %d.", failed_stage)

        prior_stage = self.checkpoint_manager.latest_completed_stage()
        if prior_stage is not None:
            logger.info("Prior checkpoint restored at stage %d.", prior_stage)
        else:
            logger.info("No prior checkpoint remains; pipeline state reset to empty.")
