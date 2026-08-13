"""
Structured Hydra/OmegaConf configuration schema for HyperMem.

This module defines the typed configuration surface used by the Hydra
composition root (``hypermem/config/config.yaml``). It is intentionally
separate from ``hypermem/config/__init__.py`` (the existing env-var driven
``ExperimentConfig``, preserved unchanged) so that adopting Hydra is purely
additive: nothing that imports ``from hypermem.config import ExperimentConfig``
needs to change.

Usage:
    from hydra import compose, initialize_config_dir
    from hypermem.config import schema  # noqa: F401  (registers dataclasses)

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="config")
"""

from dataclasses import dataclass, field

from hydra.core.config_store import ConfigStore


@dataclass
class ExperimentMetadata:
    """Identity and provenance for a single experiment run.

    Tracks experiment naming, dataset selection, and version information for
    reproducibility and experiment tracking via wandb.

    Attributes:
        experiment_name: Unique identifier for this experiment run. Used as prefix
            for output directories under results/. Defaults to "HyperMem-v3".
        run_id: Unique run identifier (typically UUID). If None, auto-generated at
            runtime. Used in wandb run tracking.
        dataset_path: Path to input conversation dataset (JSON format). Relative to
            project root. Default: data/locomo10.json.
        num_conv: Number of conversations to process from the dataset. Used to
            support partial evaluation for faster iteration.
        git_commit_sha: Git commit SHA at time of experiment start. Auto-populated
            by experiment_tracker for reproducibility. None if not in a git repo.
        git_branch: Git branch name at time of experiment start. Auto-populated for
            context. None if not in a git repo.

    Example:
        >>> from hypermem.config.schema import ExperimentMetadata
        >>> meta = ExperimentMetadata(
        ...     experiment_name="LoCoMo-Baseline",
        ...     dataset_path="data/locomo10.json",
        ...     num_conv=10
        ... )
        >>> print(f"Running {meta.experiment_name} on {meta.dataset_path}")
    """

    experiment_name: str = "HyperMem-v3"
    run_id: str | None = None
    dataset_path: str = "data/locomo10.json"
    num_conv: int = 10
    git_commit_sha: str | None = None
    git_branch: str | None = None


@dataclass
class LLMProviderConfig:
    """LLM backend selection and call parameters.

    Configures the LLM service used for episode extraction, topic aggregation,
    fact extraction, and answer generation. Supports OpenAI-compatible APIs
    (OpenRouter, vLLM) and can be extended for other providers.

    **Security note**: ``api_key`` is intentionally not stored here. Read it
    from the environment variable named by ``api_key_env`` at call time so
    secrets never round-trip through YAML or wandb config logs.

    Attributes:
        provider: LLM provider type ("openai", "vllm", or other OpenAI-compatible).
            Determines how requests are formatted and validated.
        model: Model identifier (e.g., "gpt-4.1-mini-2025-04-14",
            "google/gemini-2.5-flash"). Passed to the provider's API.
        base_url: API endpoint URL. For OpenRouter: https://openrouter.ai/api/v1.
            For local vLLM: http://localhost:8000/v1.
        api_key_env: Environment variable name containing the API key. Default
            OPENROUTER_API_KEY. Never hardcode the key itself in config.
        temperature: Sampling temperature (0.0-1.0). Lower = deterministic (good
            for extraction, retrieval). Higher = creative (good for brainstorming).
            Default 0.0 for reproducible extraction and answers.
        max_tokens: Maximum tokens in completion. Default 16384 (sufficient for
            detailed answers with context).
        max_retries: Number of retries on transient API errors (rate limits,
            timeouts). Default 10 with exponential backoff.

    Example:
        >>> from hypermem.config.schema import LLMProviderConfig
        >>> cfg = LLMProviderConfig(
        ...     provider="openai",
        ...     model="gpt-4.1-mini-2025-04-14",
        ...     base_url="https://openrouter.ai/api/v1",
        ...     temperature=0.0
        ... )
        >>> # Load API key from environment, not config
        >>> api_key = os.getenv(cfg.api_key_env)
    """

    provider: str = "openai"
    model: str = "gpt-4.1-mini-2025-04-14"
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 16384
    max_retries: int = 10


@dataclass
class StageToggleConfig:
    """Enable/disable individual pipeline stages (hypermem/main/stage*.py).

    Allows selective execution of the 6-stage pipeline, useful for:
    - Rerunning later stages without re-extracting (e.g., only retrieval tuning)
    - Debugging individual stages in isolation
    - Running in reduced-scope evaluation (e.g., skip expensive eval stage)

    Attributes:
        stage1_memory_extraction: Extract episodes from raw conversations.
            Output: episodes/, topics/ (preliminary topic clustering).
        stage2_hypergraph_extraction: Build hypergraph structure: topic refinement,
            fact extraction, hyperedge construction. Output: facts/, hypergraphs/.
        stage3_hypergraph_index: Build BM25 and dense (vector) retrieval indices.
            Output: bm25_index/, vectors/.
        stage4_hypergraph_retrieval: Perform top-down retrieval (topics → episodes → facts).
            Output: search_results.json, retrieval_logs.json.
        stage5_response: Generate answers via LLM using retrieved evidence.
            Output: responses.json.
        stage6_eval: LLM-as-judge evaluation of generated answers.
            Output: judged.json with accuracy scores.

    Typical usage patterns:
    - Full run: all True (default)
    - Rerun retrieval after config change: stages 1-3 complete, 4-6 rerun
    - Skip expensive eval: set stage6=False for quicker iteration
    - Debug extraction: set stages 2-6=False, focus on stage1 logs

    Example:
        >>> from hypermem.config.schema import StageToggleConfig
        >>> # Skip expensive evaluation for faster iteration
        >>> cfg = StageToggleConfig(stage6_eval=False)
        >>> # Run only retrieval and response (assume extraction/indexing done)
        >>> cfg = StageToggleConfig(
        ...     stage1_memory_extraction=False,
        ...     stage2_hypergraph_extraction=False,
        ...     stage3_hypergraph_index=False,
        ... )
    """

    stage1_memory_extraction: bool = True
    stage2_hypergraph_extraction: bool = True
    stage3_hypergraph_index: bool = True
    stage4_hypergraph_retrieval: bool = True
    stage5_response: bool = True
    stage6_eval: bool = True


@dataclass
class LoggingConfig:
    """Logging and experiment-tracking configuration.

    Controls log output verbosity and destination, plus experiment tracking via
    Weights & Biases (wandb). Consumed by ``hypermem.utils.logger.configure_logging``
    and ``hypermem.utils.experiment_tracker.experiment_run``.

    Attributes:
        level: Python logging level ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL").
            DEBUG includes verbose internal state; INFO for normal operation.
            Default: "INFO".
        json_format: Whether to emit logs in JSON (machine-readable) instead of
            human-readable text. Recommended for production/CI. Default: False.
        log_dir: Directory to write log files (if enabled). Relative to project root.
            Default: "logs".
        wandb_enabled: Enable Weights & Biases experiment tracking. Logs config,
            metrics, and artifacts to wandb dashboard for comparison across runs.
            Requires wandb login: `wandb login` or WANDB_API_KEY env var.
            Default: False.
        wandb_project: wandb project name (namespace for related experiments).
            Default: "hypermem".
        wandb_entity: wandb user/team entity. If None, uses default (personal account).
            Default: None.

    Configuration examples:
        - **Development**: level="DEBUG", json_format=False, wandb_enabled=False
        - **Production**: level="INFO", json_format=True, wandb_enabled=True
        - **CI/Evaluation**: level="INFO", wandb_enabled=False (no extra I/O)

    Example:
        >>> from hypermem.config.schema import LoggingConfig
        >>> # Enable detailed logging and wandb tracking
        >>> cfg = LoggingConfig(
        ...     level="DEBUG",
        ...     wandb_enabled=True,
        ...     wandb_project="hypermem-ablations",
        ...     wandb_entity="my-team"
        ... )
    """

    level: str = "INFO"
    json_format: bool = False
    log_dir: str = "logs"
    wandb_enabled: bool = False
    wandb_project: str = "hypermem"
    wandb_entity: str | None = None


@dataclass
class HyperMemConfig:
    """Root configuration composed by hypermem/config/config.yaml.

    Top-level configuration dataclass that aggregates all sub-configurations
    for the HyperMem pipeline. Composed by Hydra from YAML files in
    hypermem/config/ (main config.yaml + overrides from experiment/ dir).

    Attributes:
        experiment: Experiment identity and dataset configuration. Controls output
            directory names, run tracking, and reproducibility metadata.
        llm_provider: LLM backend selection and call parameters. Used in extraction
            (stages 1-2), response generation (stage 5), and evaluation (stage 6).
        stages: Pipeline stage toggles. Allows selective execution for iteration
            speed and debugging.
        logging: Logging verbosity, format, and wandb tracking. Controls output
            to console, files, and experiment tracking dashboards.

    Typical usage:

        >>> from hydra import compose, initialize_config_dir
        >>> from pathlib import Path
        >>> import os
        >>> from hypermem.config.schema import register_configs
        >>>
        >>> CONFIG_DIR = Path(__file__).parent / "config"
        >>> register_configs()  # Register structured configs
        >>>
        >>> # Load from config.yaml with defaults
        >>> with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        ...     cfg = compose(config_name="config")
        >>>
        >>> # Access nested config
        >>> print(f"Experiment: {cfg.experiment.experiment_name}")
        >>> print(f"LLM: {cfg.llm_provider.model}")
        >>> print(f"Logging level: {cfg.logging.level}")

    See also:
        - hypermem/config/README.md — Full configuration reference
        - hypermem/config/config.yaml — Root composition config
        - hypermem/config/defaults/ — Default values for each subsystem
        - hypermem/config/experiment/ — Experiment-specific overrides
    """

    experiment: ExperimentMetadata = field(default_factory=ExperimentMetadata)
    llm_provider: LLMProviderConfig = field(default_factory=LLMProviderConfig)
    stages: StageToggleConfig = field(default_factory=StageToggleConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def register_configs() -> None:
    """Register all structured configs with Hydra's ConfigStore.

    Makes the typed dataclasses (ExperimentMetadata, LLMProviderConfig, etc.)
    available as Hydra config schemas so that YAML composition can validate
    and merge them with structured types instead of untyped dicts.

    This function is called automatically at module import time (bottom of file),
    so explicit calls are typically unnecessary. However, calling it explicitly
    ensures schemas are registered before initialize_config_dir + compose.

    Idempotent: ConfigStore.store() overwrites on repeated calls, so this is
    safe to call multiple times (e.g., from multiple import sites).

    Typical usage:

        >>> from hypermem.config.schema import register_configs
        >>> register_configs()  # Usually automatic on import
        >>>
        >>> from hydra import initialize_config_dir, compose
        >>> with initialize_config_dir(config_dir="hypermem/config", version_base=None):
        ...     cfg = compose(config_name="config")
        >>> # cfg is now typed as HyperMemConfig, not a plain dict

    Raises:
        RuntimeError: If ConfigStore is already locked (rare; happens only if
            someone calls Hydra's initialize() before calling this function).
    """
    cs = ConfigStore.instance()
    cs.store(name="hypermem_schema", node=HyperMemConfig)
    cs.store(group="experiment", name="schema", node=ExperimentMetadata)
    cs.store(group="llm_provider", name="schema", node=LLMProviderConfig)
    cs.store(group="stages", name="schema", node=StageToggleConfig)
    cs.store(group="logging", name="schema", node=LoggingConfig)


# Register on import so `initialize_config_dir` + `compose` can resolve the
# `hypermem_schema` default referenced by config.yaml.
register_configs()
