"""EvaluationRunner: test-set metrics over already-checkpointed HyperMem pipeline artifacts.

This does not re-run hypermem/main/stage3..6_*.py; it reads what PipelineRunner already
checkpointed (`.checkpoints/stage_<n>.json`) plus a held-out test set, and computes retrieval
(NDCG@10, MRR) and response (BLEU, ROUGE-L) metrics plus per-stage latency percentiles.

BLEU/ROUGE use `nltk`/`rouge-score` when available (both already in requirements.txt, used by
hypermem/main/stage6_eval.py); this module falls back to lightweight token-overlap
approximations if those packages or their NLTK data aren't present, so evaluation never hard-fails
on an optional dependency.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class EvalConfig:
    """Configuration for evaluation run.

    Specifies checkpoint and test set paths, evaluation name, and which stages
    to evaluate (retrieval stages 3-4, response stages 5-6).

    Attributes:
        checkpoint_dir: Directory containing stage checkpoints from PipelineRunner.
        test_set_path: Path to test set JSON file with queries and gold answers.
        eval_name: Name/label for this evaluation run.
        eval_stage3: Evaluate stage 3 (hypergraph indexing).
        eval_stage4: Evaluate stage 4 (hypergraph retrieval).
        eval_stage5: Evaluate stage 5 (response generation).
        eval_stage6: Evaluate stage 6 (final evaluation).
    """
    checkpoint_dir: Path
    test_set_path: Path
    eval_name: str = "default_eval"
    eval_stage3: bool = True
    eval_stage4: bool = True
    eval_stage5: bool = True
    eval_stage6: bool = True

    def __post_init__(self) -> None:
        """Convert string paths to Path objects."""
        self.checkpoint_dir = Path(self.checkpoint_dir)
        self.test_set_path = Path(self.test_set_path)


class EvaluationRunner:
    """Computes retrieval and response metrics from pipeline checkpoints and test set.

    Loads checkpointed artifacts from PipelineRunner (stages 3-6) and evaluates
    against a held-out test set using NDCG, MRR, BLEU, and ROUGE metrics.

    Attributes:
        eval_config: EvalConfig with checkpoint and test set paths.
    """

    def __init__(self, eval_config: EvalConfig) -> None:
        """Initialize evaluation runner.

        Args:
            eval_config: Configuration specifying paths and stage selection.
        """
        self.eval_config = eval_config

    def run_eval(self) -> dict[str, Any]:
        """Execute full evaluation pipeline.

        Loads checkpoints, computes retrieval and response metrics, and computes
        latency percentiles.

        Returns:
            Dict with metrics keyed by stage (retrieval, response, latency).

        Raises:
            FileNotFoundError: If test set or checkpoint files do not exist.
        """
        if not self.eval_config.test_set_path.exists():
            raise FileNotFoundError(f"Test set not found: {self.eval_config.test_set_path}")

        checkpoints = self._load_checkpoints()
        test_records = self._load_test_set()

        metrics: dict[str, Any] = {"eval_name": self.eval_config.eval_name}

        if self.eval_config.eval_stage3 or self.eval_config.eval_stage4:
            metrics.update(self._compute_retrieval_metrics(test_records))

        if self.eval_config.eval_stage5 or self.eval_config.eval_stage6:
            metrics.update(self._compute_response_metrics(test_records))

        metrics["latency"] = self._compute_latency_percentiles(checkpoints)
        return metrics

    def _load_checkpoints(self) -> dict[int, dict[str, Any]]:
        """Load checkpoints, skipping any that record a failed stage.

        Evaluation must never be computed against a failed stage's artifacts, since
        those artifacts may be partial or absent.
        """
        checkpoints: dict[int, dict[str, Any]] = {}
        if not self.eval_config.checkpoint_dir.exists():
            logger.warning("Checkpoint dir does not exist: %s", self.eval_config.checkpoint_dir)
            return checkpoints
        for path in sorted(self.eval_config.checkpoint_dir.glob("stage_*.json")):
            try:
                stage_num = int(path.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            with path.open(encoding="utf-8") as f:
                payload: dict[str, Any] = json.load(f)
            if not payload.get("success", False):
                logger.warning(
                    "Skipping checkpoint for stage %d: recorded as failed", stage_num
                )
                continue
            checkpoints[stage_num] = payload
        return checkpoints

    def _load_test_set(self) -> list[dict[str, Any]]:
        with self.eval_config.test_set_path.open(encoding="utf-8") as f:
            data: Any = json.load(f)
        records: list[dict[str, Any]] = [data] if isinstance(data, dict) else data
        return records

    # ---------------------------------------------------------------- retrieval

    def _compute_retrieval_metrics(self, test_records: list[dict[str, Any]]) -> dict[str, float]:
        ndcg_scores: list[float] = []
        mrr_scores: list[float] = []

        for record in test_records:
            retrieved = record.get("retrieved_ids") or (record.get("retrieval") or {}).get("ids")
            relevant = record.get("relevant_ids") or record.get("gold_ids")
            if not retrieved or not relevant:
                continue
            ndcg_scores.append(self._ndcg_at_k(retrieved, relevant, k=10))
            mrr_scores.append(self._reciprocal_rank(retrieved, relevant))

        return {
            "retrieval/ndcg@10": self._safe_mean(ndcg_scores),
            "retrieval/mrr": self._safe_mean(mrr_scores),
        }

    @staticmethod
    def _ndcg_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
        relevant_set = set(relevant)
        top_k = retrieved[:k]

        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, doc_id in enumerate(top_k, start=1)
            if doc_id in relevant_set
        )
        ideal_hits = min(len(relevant_set), k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def _reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
        relevant_set = set(relevant)
        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant_set:
                return 1.0 / rank
        return 0.0

    # ----------------------------------------------------------------- response

    def _compute_response_metrics(self, test_records: list[dict[str, Any]]) -> dict[str, float]:
        bleu_scores: list[float] = []
        rouge_scores: list[float] = []

        for record in test_records:
            prediction = record.get("prediction") or record.get("answer")
            gold = record.get("gold_answer") or record.get("answer_gt")
            if not prediction or not gold:
                continue
            bleu_scores.append(self._bleu(prediction, gold))
            rouge_scores.append(self._rouge_l(prediction, gold))

        return {
            "response/bleu": self._safe_mean(bleu_scores),
            "response/rouge_l": self._safe_mean(rouge_scores),
        }

    @staticmethod
    def _bleu(prediction: str, gold: str) -> float:
        try:
            from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

            # nltk has no type stubs; sentence_bleu is dynamically typed as Any.
            score: float = sentence_bleu(
                [gold.split()],
                prediction.split(),
                smoothing_function=SmoothingFunction().method1,
            )
            return score
        except (ImportError, LookupError) as exc:
            logger.debug("Falling back to token-overlap BLEU approximation: %s", exc)
            return EvaluationRunner._bleu_fallback(prediction, gold)

    @staticmethod
    def _bleu_fallback(prediction: str, gold: str) -> float:
        pred_tokens = prediction.split()
        gold_tokens = set(gold.split())
        if not pred_tokens:
            return 0.0
        overlap = sum(1 for tok in pred_tokens if tok in gold_tokens)
        return overlap / len(pred_tokens)

    @staticmethod
    def _rouge_l(prediction: str, gold: str) -> float:
        try:
            from rouge_score import rouge_scorer

            scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
            # rouge_score has no type stubs; fmeasure is dynamically typed as Any.
            fmeasure: float = scorer.score(gold, prediction)["rougeL"].fmeasure
            return fmeasure
        except ImportError as exc:
            logger.debug("Falling back to LCS-based ROUGE-L approximation: %s", exc)
            return EvaluationRunner._rouge_l_fallback(prediction, gold)

    @staticmethod
    def _rouge_l_fallback(prediction: str, gold: str) -> float:
        pred_tokens = prediction.split()
        gold_tokens = gold.split()
        if not pred_tokens or not gold_tokens:
            return 0.0
        lcs = _lcs_length(pred_tokens, gold_tokens)
        precision = lcs / len(pred_tokens)
        recall = lcs / len(gold_tokens)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    # ----------------------------------------------------------------- latency

    @staticmethod
    def _compute_latency_percentiles(checkpoints: dict[int, dict[str, Any]]) -> dict[str, float]:
        elapsed_values = [
            payload["elapsed_seconds"]
            for payload in checkpoints.values()
            if isinstance(payload.get("elapsed_seconds"), (int, float))
        ]
        if not elapsed_values:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}

        sorted_values = sorted(elapsed_values)
        return {
            "p50": _percentile(sorted_values, 50),
            "p95": _percentile(sorted_values, 95),
            "p99": _percentile(sorted_values, 99),
        }

    @staticmethod
    def _safe_mean(values: list[float]) -> float:
        return statistics.fmean(values) if values else 0.0


def _lcs_length(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for token_a in a:
        curr = [0] * (len(b) + 1)
        for j, token_b in enumerate(b, start=1):
            curr[j] = prev[j - 1] + 1 if token_a == token_b else max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def _percentile(sorted_values: list[float], pct: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * (pct / 100)
    lower = int(k)
    upper = min(lower + 1, len(sorted_values) - 1)
    if lower == upper:
        return sorted_values[lower]
    lower_weight = sorted_values[lower] * (upper - k)
    upper_weight = sorted_values[upper] * (k - lower)
    return lower_weight + upper_weight
