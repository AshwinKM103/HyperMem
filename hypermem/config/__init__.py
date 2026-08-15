"""HyperMem configuration management via environment variables.

Provides ExperimentConfig class that reads settings from environment variables
(HYPERMEM_* prefix) and .env files. This is the legacy configuration approach,
kept for backward compatibility alongside the newer Hydra schema-based config.

Environment Variables:
    HYPERMEM_EXPERIMENT_NAME: Experiment identifier (default: HyperMem-v3)
    HYPERMEM_BM25_INDEXING_MODE: 'pooled' or 'per_level' (default: pooled)
    HYPERMEM_FUSE_HYPEREDGE_WEIGHTS: 'true' or 'false' (default: false)
    EMBEDDING_BASE_URL: URL for embedding service (default: http://localhost:11810/v1)
    RERANKER_BASE_URL: URL for reranker service (default: http://localhost:12810)
    HYPERMEM_INITIAL_CANDIDATES: Initial retrieval candidates (default: 100)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv

from hypermem.config.constants import (
    DEFAULT_EPISODE_TOP_K,
    DEFAULT_FACT_TOP_K,
    DEFAULT_INITIAL_CANDIDATES,
    DEFAULT_MAX_CONCURRENT_REQUESTS,
    DEFAULT_NUM_CONVERSATIONS,
    DEFAULT_SERVICE_MAX_RETRIES,
    DEFAULT_TOPIC_TOP_K,
    LLM_MAX_TOKENS_DEFAULT,
    LLM_MAX_TOKENS_VLLM,
    NODE_EMBEDDING_UPDATE_WEIGHT,
)

# Load .env from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# ==================== Path Configuration ====================
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# ==================== Environment Variable Helpers ====================
# Consolidates the type-conversion logic that was previously duplicated at
# each os.environ.get() call site (str, int, bool parsing all inline).


def _env_str(name: str, default: str) -> str:
    """Read a string env var with a default, under the HYPERMEM_/service prefix given in `name`."""
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    """Read an int env var with a default, raising a clear error on bad values."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"Environment variable {name}={raw!r} is not a valid int") from e


def _env_bool(name: str, default: bool) -> bool:
    """Read a bool env var ('true'/'false', case-insensitive) with a default."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() == "true"


class ExperimentConfig:
    """Configuration for HyperMem experiments via environment variables.

    Centralizes all pipeline settings including dataset paths, retrieval parameters,
    embedding/reranker service URLs, and feature flags. Configuration is read from
    environment variables (HYPERMEM_* prefix) and .env file for flexibility.

    Attributes:
        experiment_name: Unique identifier for experiment (env: HYPERMEM_EXPERIMENT_NAME).
        dataset_path: Path to input conversation dataset (JSON format).
        bm25_indexing_mode: 'pooled' or 'per_level' for BM25 corpus construction.
        fuse_hyperedge_weights: Whether to fuse hyperedge weights at retrieval.
        embedding_config: Dict with 'model_name' and 'base_url' for embedding API.
        retrieval_config: Dict with retrieval parameter names (topic_top_k, etc.).
        reranker_config: Dict with reranker model and endpoint configuration.
    """
    # ==================== General ====================
    experiment_name: str = _env_str("HYPERMEM_EXPERIMENT_NAME", "HyperMem-v3")
    dataset_path: str = str(DATA_DIR / "locomo10.json")
    num_conv: int = DEFAULT_NUM_CONVERSATIONS

    # ==================== Stage 2: Index Building ====================
    hyperedge_emb_aggregate_type: str = "sum"
    node_emb_update_weight: float = NODE_EMBEDDING_UPDATE_WEIGHT

    # BM25 corpus pooling (ADR 0004 G6): "pooled" matches the code as originally found (one
    # BM25Okapi/IDF over facts+episodes+topics combined); "per_level" is the variant under
    # LoCoMo before/after evaluation (one BM25Okapi per node type). Paper is silent on this,
    # so "pooled" stays the default until a comparison run picks a winner.
    bm25_indexing_mode: str = _env_str("HYPERMEM_BM25_INDEXING_MODE", "pooled")

    # Hyperedge weight fusion at retrieval (ADR 0004 G4): when True, w^E/w^F (paid for at
    # extraction time) are fused into the BM25/vector scores at retrieval; when False, scores
    # pass through unmodified (the code as originally found). Default False until a LoCoMo
    # before/after run justifies the LLM cost.
    fuse_hyperedge_weights: bool = _env_bool("HYPERMEM_FUSE_HYPEREDGE_WEIGHTS", False)

    embedding_config: dict[str, Any] = {
        "model_name": "Qwen3-Embedding-4B",
        "base_url": _env_str("EMBEDDING_BASE_URL", "http://localhost:11810/v1"),
    }
    embedding_max_retries: int = DEFAULT_SERVICE_MAX_RETRIES

    # ==================== Stage 3: Retrieval ====================
    retrieval_type: str = "rrf"
    rerank_type: str = "fix"
    hypergraph_retrieval_output_type: str = "011"

    retrieval_config: dict[str, Any] = {
        "initial_candidates": _env_int("HYPERMEM_INITIAL_CANDIDATES", DEFAULT_INITIAL_CANDIDATES),
        "topic_top_k": _env_int("HYPERMEM_TOPIC_TOP_K", DEFAULT_TOPIC_TOP_K),
        "episode_top_k": _env_int("HYPERMEM_EPISODE_TOP_K", DEFAULT_EPISODE_TOP_K),
        "fact_top_k": _env_int("HYPERMEM_FACT_TOP_K", DEFAULT_FACT_TOP_K),
    }
    adaptive_retrieval_config: dict[str, Any] = {
        "factual": {
            "initial_candidates": 180,
            "topic_top_k": 8,
            "episode_top_k": 16,
            "fact_top_k": 24,
        },
        "temporal": {
            "initial_candidates": 200,
            "topic_top_k": 10,
            "episode_top_k": 20,
            "fact_top_k": 30,
        },
        "reasoning": {
            "initial_candidates": 250,
            "topic_top_k": 12,
            "episode_top_k": 25,
            "fact_top_k": 35,
        },
        "commonsense": {
            "initial_candidates": 180,
            "topic_top_k": 8,
            "episode_top_k": 16,
            "fact_top_k": 24,
        },
        "default": {
            "initial_candidates": 200,
            "topic_top_k": 10,
            "episode_top_k": 20,
            "fact_top_k": 30,
        },
    }

    temporal_enhancement: bool = True

    use_reranker: bool = _env_bool("HYPERMEM_USE_RERANKER", True)
    reranker_config: dict[str, Any] = {
        "model_name": "Qwen3-Reranker-4B",
        "base_url": _env_str("RERANKER_BASE_URL", "http://localhost:12810"),
    }
    reranker_max_retries: int = DEFAULT_SERVICE_MAX_RETRIES

    # ==================== Stage 4: Response Generation ====================
    answer_type: str = "cot"
    llm_service: str = "openai"

    llm_config: dict[str, Any] = {
        "openai": {
            "llm_provider": "openai",
            "model": "gpt-4.1-mini-2025-04-14",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": _env_str("OPENROUTER_API_KEY", ""),
            "temperature": 0,
            "max_tokens": LLM_MAX_TOKENS_DEFAULT,
        },
        "gemini": {
            "llm_provider": "openai",
            "model": "google/gemini-2.5-flash",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": _env_str("OPENROUTER_API_KEY", ""),
            "temperature": 0.3,
            "max_tokens": LLM_MAX_TOKENS_DEFAULT,
        },
        "vllm": {
            "llm_provider": "openai",
            "model": "Qwen3-30B",
            "base_url": _env_str("VLLM_BASE_URL", "http://localhost:8000/v1"),
            "api_key": "unused",
            "temperature": 0,
            "max_tokens": LLM_MAX_TOKENS_VLLM,
        },
    }

    judge_llm_config: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": _env_str("OPENROUTER_API_KEY", ""),
        "temperature": 0,
    }

    llm_max_retries: int = DEFAULT_SERVICE_MAX_RETRIES
    max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS

    # ==================== Derived Paths ====================
    @classmethod
    def experiment_dir(cls) -> Path:
        return RESULTS_DIR / cls.experiment_name

    @classmethod
    def episodes_dir(cls) -> Path:
        return cls.experiment_dir() / "episodes"

    @classmethod
    def hypergraph_dir(cls) -> Path:
        return cls.experiment_dir() / "hypergraphs"

    @classmethod
    def facts_dir(cls) -> Path:
        return cls.experiment_dir() / "facts"

    @classmethod
    def topics_dir(cls) -> Path:
        return cls.experiment_dir() / "topics"

    @classmethod
    def token_stats_dir(cls) -> Path:
        return cls.experiment_dir() / "token_stats"

    @classmethod
    def bm25_index_dir(cls) -> Path:
        return cls.experiment_dir() / "bm25_index"

    @classmethod
    def vectors_dir(cls) -> Path:
        return cls.experiment_dir() / "vectors"


def _build_experiment_name() -> str:
    parts = [ExperimentConfig.experiment_name]

    if ExperimentConfig.retrieval_type in ("vector", "rrf"):
        parts.append(ExperimentConfig.hyperedge_emb_aggregate_type)
        parts.append(f"alpha{ExperimentConfig.node_emb_update_weight}")

    if ExperimentConfig.retrieval_type in ("vector", "rrf"):
        parts.append(f"{ExperimentConfig.retrieval_type.upper()}")
        if ExperimentConfig.rerank_type == "ada":
            parts.append(ExperimentConfig.rerank_type)
        else:
            rc = ExperimentConfig.retrieval_config
            parts.append(
                f"{ExperimentConfig.rerank_type}-{rc['initial_candidates']}-{rc['topic_top_k']}-{rc['episode_top_k']}-{rc['fact_top_k']}"
            )
    else:
        parts.append(ExperimentConfig.retrieval_type)
    parts.append(f"r{ExperimentConfig.hypergraph_retrieval_output_type}")

    if ExperimentConfig.use_reranker:
        parts.append("rerank")
    else:
        parts.append("wo-rerank")

    parts.append(f"{ExperimentConfig.answer_type}")

    return "_".join(parts)


ExperimentConfig.experiment_name = _build_experiment_name()
