"""Centralized metric logging for the HyperMem pipeline (wandb + JSONL file).

wandb usage is fully optional; when unavailable or disabled, MetricsTracker still writes every
stage's metrics to `<experiment_dir>/metrics.jsonl` so runs remain auditable without tracking
infrastructure.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from hypermem.config import ExperimentConfig

try:
    import wandb
except ImportError:  # pragma: no cover - exercised when the optional extra isn't installed
    wandb = None


class MetricPhase(str, Enum):
    """Enumeration of metric phases corresponding to HyperMem pipeline stages.

    Each stage has an associated metric phase for tracking stage-specific metrics.
    """

    STAGE1_EXTRACTION = "stage1_extraction"
    STAGE2_HG_EXTRACTION = "stage2_hg_extraction"
    STAGE3_INDEX = "stage3_index"
    STAGE4_RETRIEVAL = "stage4_retrieval"
    STAGE5_RESPONSE = "stage5_response"
    STAGE6_EVAL = "stage6_eval"


@dataclass
class StageMetrics:
    """Metrics collected from a single pipeline stage.

    Bundles scalar metrics (timings, counts) and histogram metrics (distributions)
    with a timestamp for tracking when the metrics were recorded.

    Attributes:
        phase: MetricPhase indicating which stage these metrics are from.
        scalar_metrics: Dict of scalar metric name to value (e.g., elapsed time).
        histogram_metrics: Dict of histogram metric name to list of values.
        timestamp: ISO format timestamp when metrics were recorded.
    """
    phase: MetricPhase
    scalar_metrics: dict[str, float] = field(default_factory=dict)
    histogram_metrics: dict[str, list[float]] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class MetricsTracker:
    """Tracks and logs metrics for HyperMem pipeline stages.

    Logs metrics to JSONL file and optionally to Weights & Biases (wandb).
    Always writes to local file for auditability even when wandb is unavailable.

    Attributes:
        experiment_id: Unique identifier for the experiment run.
        config: ExperimentConfig with results directory settings.
        use_wandb: True if wandb is enabled and available.
    """

    def __init__(
        self,
        experiment_id: str,
        config: ExperimentConfig,
        use_wandb: bool = False,
    ) -> None:
        """Initialize metrics tracker.

        Args:
            experiment_id: Unique experiment identifier.
            config: ExperimentConfig with directory settings.
            use_wandb: Enable wandb logging if available (default: False).
        """
        self.experiment_id = experiment_id
        self.config = config
        self.use_wandb = use_wandb and wandb is not None
        if use_wandb and wandb is None:
            logger.warning(
                "use_wandb=True but wandb is not installed; metrics will only be logged to file."
            )

        self._experiment_dir = self._resolve_experiment_dir(config)
        self._experiment_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_file = self._experiment_dir / "metrics.jsonl"

        self._stage_history: list[StageMetrics] = []
        self._e2e_metrics: dict[str, Any] = {}

    @staticmethod
    def _resolve_experiment_dir(config: ExperimentConfig) -> Path:
        experiment_dir_fn = getattr(config, "experiment_dir", None)
        if callable(experiment_dir_fn):
            return Path(experiment_dir_fn())
        results_dir = getattr(config, "results_dir", "results")
        experiment_name = getattr(config, "experiment_name", "default")
        return Path(results_dir) / experiment_name

    def log_stage_metrics(self, stage_metrics: StageMetrics) -> None:
        self._stage_history.append(stage_metrics)
        self._log_to_file(stage_metrics)

        if self.use_wandb and wandb is not None and wandb.run is not None:
            payload: dict[str, Any] = dict(stage_metrics.scalar_metrics)
            for name, values in stage_metrics.histogram_metrics.items():
                payload[name] = wandb.Histogram(values)
            wandb.log(payload, commit=True)

        logger.info(
            "Logged metrics for %s: %s", stage_metrics.phase.value, stage_metrics.scalar_metrics
        )

    def log_end_to_end_metrics(self, e2e_metrics: dict[str, Any]) -> None:
        self._e2e_metrics.update(e2e_metrics)
        if self.use_wandb and wandb is not None and wandb.run is not None:
            wandb.run.summary.update(e2e_metrics)
        logger.info("Logged end-to-end metrics: %s", e2e_metrics)

    def get_all_metrics(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "stages": [
                {
                    "phase": sm.phase.value,
                    "scalar_metrics": sm.scalar_metrics,
                    "histogram_metrics": sm.histogram_metrics,
                    "timestamp": sm.timestamp,
                }
                for sm in self._stage_history
            ],
            "end_to_end": self._e2e_metrics,
        }

    def _log_to_file(self, stage_metrics: StageMetrics) -> None:
        record = {
            "experiment_id": self.experiment_id,
            "phase": stage_metrics.phase.value,
            "scalar_metrics": stage_metrics.scalar_metrics,
            "histogram_metrics": stage_metrics.histogram_metrics,
            "timestamp": stage_metrics.timestamp,
        }
        with self._metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
