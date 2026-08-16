"""
Structured Hydra Configuration Schema for HyperMem Pipeline.

Defines typed configuration dataclasses (HyperMemConfig and sub-components) and
registers them with Hydra's ConfigStore for schema validation and defaults. Enables
declarative configuration composition via YAML files with type checking and
early error detection.

Configuration hierarchy:
    - HyperMemConfig: Root configuration container
    - ExperimentMetadata: Experiment naming, dataset, versioning
    - LLMProviderConfig: LLM backend selection and parameters
    - StagesConfig: Per-stage feature flags and parameters
    - LoggingConfig: Logging level and output destinations

Features:
    - Type validation: Hydra enforces types at config composition time
    - Nested composition: Merge experiment YAML with base config.yaml
    - Schema registration: ConfigStore makes schemas discoverable
    - Defaults: Declarative defaults for all parameters

Usage:
    Hydra config includes ``- hypermem_schema`` in defaults list to apply this schema
    for validation and type hints. Composed configs yield HyperMemConfig-typed results.

Example:
    >>> from hydra import compose, initialize_config_dir
    >>> from hypermem.config.schema import HyperMemConfig
    >>> with initialize_config_dir(config_dir="hypermem/config", version_base=None):
    ...     cfg = compose(config_name="config", overrides=["experiment=baseline"])
    ...     print(cfg.llm_provider.model)  # Type-checked access

See also:
    - hypermem/config/config.yaml: Base configuration
    - hypermem/config/experiment/*.yaml: Experiment variants
    - hypermem/config/__init__.py: Environment variable-driven config (legacy)
"""

from dataclasses import dataclass, field

from hydra.core.config_store import ConfigStore


@dataclass
class ExperimentMetadata:
    """Identity and provenance for a single experiment run.

    Holds experiment naming, dataset selection, and version metadata used for
    reproducibility, output directory naming, and wandb run tracking.

    Attributes:
        experiment_name: Identifier for this experiment run. Used as the prefix
            for output directories under ``results/``. Default: "HyperMem-v3".
        run_id: Run identifier, typically a UUID. When None, it is generated at
            runtime and reported to wandb. Default: None.
        dataset_path: Path to the input conversation dataset in JSON format,
            relative to the project root. Default: "data/locomo10.json".
        num_conv: Number of conversations to read from the dataset. Lower values
            give faster partial evaluations. Default: 10.
        git_commit_sha: Git commit SHA recorded at experiment start. Populated by
            the experiment tracker; None outside a git repository. Default: None.
        git_branch: Git branch name recorded at experiment start. Populated by the
            experiment tracker; None outside a git repository. Default: None.

    Example:
        >>> from hypermem.config.schema import ExperimentMetadata
        >>> meta = ExperimentMetadata(
        ...     experiment_name="LoCoMo-Baseline",
        ...     dataset_path="data/locomo10.json",
        ...     num_conv=10,
        ... )
        >>> f"{meta.experiment_name} over {meta.num_conv} conversations"
        'LoCoMo-Baseline over 10 conversations'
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
    fact extraction, answer generation, and LLM-as-judge evaluation. Targets
    OpenAI-compatible APIs such as OpenRouter and local vLLM servers.

    Security: the API key is never stored in this dataclass. ``api_key_env``
    names the environment variable to read at call time, so secrets do not pass
    through YAML files or wandb config logs.

    Attributes:
        provider: Provider type, such as "openai" or "vllm". Determines request
            formatting and validation. Default: "openai".
        model: Model identifier passed to the provider API, for example
            "gpt-4.1-mini-2025-04-14" or "google/gemini-2.5-flash".
            Default: "gpt-4.1-mini-2025-04-14".
        base_url: API endpoint URL. OpenRouter uses
            "https://openrouter.ai/api/v1"; a local vLLM server uses
            "http://localhost:8000/v1". Default: "https://openrouter.ai/api/v1".
        api_key_env: Name of the environment variable holding the API key.
            Default: "OPENROUTER_API_KEY".
        temperature: Sampling temperature in the range 0.0-1.0. Lower values give
            deterministic extraction and answers; higher values give more varied
            generations. Default: 0.0.
        max_tokens: Maximum tokens in a completion. Default: 16384, which fits
            detailed answers that quote retrieved evidence.
        max_retries: Retry attempts for transient API errors such as rate limits
            and timeouts, applied with exponential backoff. Default: 10.

    Example:
        >>> import os
        >>> from hypermem.config.schema import LLMProviderConfig
        >>> cfg = LLMProviderConfig(
        ...     provider="openai",
        ...     model="gpt-4.1-mini-2025-04-14",
        ...     base_url="https://openrouter.ai/api/v1",
        ...     temperature=0.0,
        ... )
        >>> api_key = os.environ[cfg.api_key_env]  # read the secret at call time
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
    """Per-stage on/off switches for the six-stage pipeline.

    Each flag controls whether the corresponding stage module under
    ``hypermem/main/`` runs. Disabling completed stages lets a run reuse their
    outputs on disk instead of recomputing them.

    Attributes:
        stage1_memory_extraction: Extracts episodes from raw conversations and
            produces a preliminary topic clustering. Writes ``episodes/`` and
            ``topics/``. Default: True.
        stage2_hypergraph_extraction: Refines topics, extracts facts, and builds
            hyperedges. Writes ``facts/`` and ``hypergraphs/``. Default: True.
        stage3_hypergraph_index: Builds the BM25 and dense vector retrieval
            indices. Writes ``bm25_index/`` and ``vectors/``. Default: True.
        stage4_hypergraph_retrieval: Runs top-down retrieval from topics to
            episodes to facts. Writes ``search_results.json`` and
            ``retrieval_logs.json``. Default: True.
        stage5_response: Generates answers with the LLM from retrieved evidence.
            Writes ``responses.json``. Default: True.
        stage6_eval: Scores generated answers with an LLM judge. Writes
            ``judged.json`` with accuracy scores. Default: True.

    Common combinations:
        - Full run: every flag True.
        - Retrieval tuning: stages 1-3 False, stages 4-6 True, reusing existing
          episodes, facts, and indices.
        - Fast iteration: ``stage6_eval=False`` to skip judge API calls.
        - Extraction debugging: stages 2-6 False to inspect stage 1 output alone.

    Example:
        >>> from hypermem.config.schema import StageToggleConfig
        >>> retrieval_only = StageToggleConfig(
        ...     stage1_memory_extraction=False,
        ...     stage2_hypergraph_extraction=False,
        ...     stage3_hypergraph_index=False,
        ... )
        >>> retrieval_only.stage4_hypergraph_retrieval
        True
    """

    stage1_memory_extraction: bool = True
    stage2_hypergraph_extraction: bool = True
    stage3_hypergraph_index: bool = True
    stage4_hypergraph_retrieval: bool = True
    stage5_response: bool = True
    stage6_eval: bool = True


@dataclass
class LoggingConfig:
    """Log output and experiment-tracking settings.

    Controls verbosity, log format, and log destination, plus Weights & Biases
    tracking. Consumed by ``hypermem.utils.logger.configure_logging`` and
    ``hypermem.utils.experiment_tracker.experiment_run``.

    Attributes:
        level: Python logging level: "DEBUG", "INFO", "WARNING", "ERROR", or
            "CRITICAL". DEBUG includes per-stage internal state. Default: "INFO".
        json_format: Emit structured JSON log records instead of human-readable
            text. Use JSON for CI and production log ingestion. Default: False.
        log_dir: Directory for log files, relative to the project root.
            Default: "logs".
        wandb_enabled: Send config, metrics, and artifacts to Weights & Biases.
            Requires credentials from ``wandb login`` or the ``WANDB_API_KEY``
            environment variable. Default: False.
        wandb_project: wandb project name that groups related runs.
            Default: "hypermem".
        wandb_entity: wandb user or team. When None, wandb uses the account
            default. Default: None.

    Common combinations:
        - Local development: level="DEBUG", json_format=False, wandb_enabled=False.
        - Production runs: level="INFO", json_format=True, wandb_enabled=True.
        - CI evaluation: level="INFO", json_format=True, wandb_enabled=False.

    Example:
        >>> from hypermem.config.schema import LoggingConfig
        >>> cfg = LoggingConfig(
        ...     level="DEBUG",
        ...     wandb_enabled=True,
        ...     wandb_project="hypermem-ablations",
        ...     wandb_entity="my-team",
        ... )
        >>> cfg.wandb_project
        'hypermem-ablations'
    """

    level: str = "INFO"
    json_format: bool = False
    log_dir: str = "logs"
    wandb_enabled: bool = False
    wandb_project: str = "hypermem"
    wandb_entity: str | None = None


@dataclass
class HyperMemConfig:
    """Root configuration for a HyperMem pipeline run.

    Aggregates the four configuration groups into one typed object. Registered
    with Hydra's ``ConfigStore`` as ``hypermem_schema``; a config whose
    ``defaults:`` list includes ``- hypermem_schema`` composes into an instance
    of this class, and each attribute name below is the corresponding YAML key.

    Attributes:
        experiment: Experiment identity, dataset selection, and provenance
            metadata. Drives output directory names and run tracking.
        llm_provider: LLM backend and call parameters used by extraction
            (stages 1-2), response generation (stage 5), and evaluation (stage 6).
        stages: Per-stage on/off switches for selective execution.
        logging: Log level, format, destination, and wandb tracking settings.

    Example:
        >>> from hypermem.config.schema import HyperMemConfig
        >>> cfg = HyperMemConfig()
        >>> cfg.experiment.experiment_name
        'HyperMem-v3'
        >>> cfg.stages.stage6_eval
        True

    See also:
        - hypermem/config/README.md — configuration reference
        - hypermem/config/config.yaml — root composition config
        - hypermem/config/defaults/ — default values per subsystem
        - hypermem/config/experiment/ — experiment-specific overrides
    """

    experiment: ExperimentMetadata = field(default_factory=ExperimentMetadata)
    llm_provider: LLMProviderConfig = field(default_factory=LLMProviderConfig)
    stages: StageToggleConfig = field(default_factory=StageToggleConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def register_configs() -> None:
    """Register the structured configs with Hydra's ConfigStore.

    Stores ``HyperMemConfig`` under the name ``hypermem_schema`` and each
    sub-dataclass under its config group (``experiment``, ``llm_provider``,
    ``stages``, ``logging``) with the name ``schema``. A YAML config can then
    reference these entries in its ``defaults:`` list to compose with type
    validation instead of an untyped ``DictConfig``.

    The module calls this function on import, so most callers never invoke it
    directly. Call it explicitly to guarantee registration before
    ``initialize_config_dir`` and ``compose`` in code that imports the module
    lazily. Repeated calls are safe: ``ConfigStore.store`` overwrites existing
    entries.

    Example:
        >>> from hydra.core.config_store import ConfigStore
        >>> from hypermem.config.schema import register_configs
        >>> register_configs()
        >>> "hypermem_schema.yaml" in ConfigStore.instance().repo
        True

    Raises:
        RuntimeError: If the ConfigStore is locked, which occurs when Hydra's
            ``initialize()`` has already run.
    """
    cs = ConfigStore.instance()
    cs.store(name="hypermem_schema", node=HyperMemConfig)
    cs.store(group="experiment", name="schema", node=ExperimentMetadata)
    cs.store(group="llm_provider", name="schema", node=LLMProviderConfig)
    cs.store(group="stages", name="schema", node=StageToggleConfig)
    cs.store(group="logging", name="schema", node=LoggingConfig)


# Register on import so the schemas are in the ConfigStore before any Hydra
# composition runs.
register_configs()
