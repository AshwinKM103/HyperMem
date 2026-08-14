"""Root-logger configuration driven by the Hydra config tree.

Kept separate from hypermem/utils/logger.py (which hands out per-module loggers on demand)
because this module owns process-wide handler setup for the train.py entry point.
"""

from __future__ import annotations

import logging
from pathlib import Path

from omegaconf import DictConfig

_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(cfg: DictConfig) -> None:
    """Configure the root logger from `cfg.logging` (level, log_dir, log_file).

    Sets up process-wide logging by configuring the root logger with console and
    file handlers. Reads configuration from cfg.logging (OmegaConf DictConfig).

    This is a one-time setup function, typically called early in the pipeline
    (e.g., in train.py main()). It replaces any existing root logger handlers
    to avoid accumulating duplicate handlers on repeated calls.

    Args:
        cfg: OmegaConf DictConfig with .logging.level (e.g. "DEBUG", "INFO") and
            .logging.log_dir (path to write logs/). Expected to have defaults
            from hypermem/config/defaults/logging.yaml if not overridden.

    Behavior:
        - Sets root logger level to cfg.logging.level (default "INFO")
        - Removes any existing handlers (idempotent)
        - Adds console handler (stdout, same level)
        - Adds file handler to logs/<log_file> if log_dir can be created and
          written to; otherwise falls back to console-only logging and emits
          a warning instead of raising.
        - Both handlers use consistent formatting: "YYYY-MM-DD HH:MM:SS - name - level - message"

    Idempotent: safe to call multiple times in the same process without accumulating
    duplicate handlers. Subsequent calls just reset the level and re-add handlers.

    Example:
        >>> from omegaconf import DictConfig
        >>> from hypermem.pipeline.logging_utils import configure_logging
        >>>
        >>> cfg = DictConfig({
        ...     "logging": {
        ...         "level": "DEBUG",
        ...         "log_dir": "logs",
        ...         "log_file": "pipeline.log"
        ...     }
        ... })
        >>> configure_logging(cfg)  # Now root logger outputs DEBUG+ to console and logs/pipeline.log

    Raises:
        (No exceptions; gracefully falls back to console-only logging if
        log_dir is not writable, e.g. a read-only or permission-denied path.)
    """
    log_cfg = cfg.get("logging", {})
    level_name = str(log_cfg.get("level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)

    log_dir = Path(str(log_cfg.get("log_dir", "results/logs")))
    log_file = log_dir / str(log_cfg.get("log_file", "train.log"))

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    file_handler: logging.FileHandler | None = None
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "Cannot write logs to %s (%s); falling back to console-only logging.",
            log_dir,
            exc,
        )

    if file_handler is not None:
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    logging.getLogger(__name__).info(
        "Logging configured: level=%s file=%s",
        level_name,
        log_file if file_handler is not None else "<console-only>",
    )
