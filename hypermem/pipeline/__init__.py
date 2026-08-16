"""
Pipeline Orchestration and Experiment Management Package.

Provides infrastructure for managing end-to-end HyperMem evaluation runs. Handles
Hydra configuration composition, logging setup, experiment tracking (wandb), and
stage execution coordination. Shells out to stage scripts via subprocess to maintain
isolation and reproducibility.

Key components:
    - PipelineRunner: Executes stages in sequence with checkpoint recovery
    - CheckpointManager: Persists stage results for resumption
    - experiment_run(): Context manager for wandb tracking lifecycle
    - logging_utils: Structured logging configuration

Design:
    This package orchestrates but does not import or modify stage scripts. Each
    stage (hypermem/main/stageN_*.py) is executed as a subprocess, maintaining
    isolation and allowing independent testing/debugging.

Features:
    - Checkpoint-based resume from intermediate stages
    - Structured experiment tracking with wandb
    - Configuration composition via Hydra
    - Graceful degradation when optional dependencies (wandb) are unavailable

See also:
    - hypermem/main/train.py: CLI entry point for experiment runs
    - hypermem/main/eval.py: Standalone evaluation runner
"""
