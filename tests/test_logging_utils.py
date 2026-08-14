"""Regression tests for graceful degradation when log_dir is unwritable (Phase 4 review #5)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
from omegaconf import DictConfig

from hypermem.pipeline.logging_utils import configure_logging


@pytest.fixture(autouse=True)
def _restore_root_logger():
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)
    original_level = root_logger.level
    yield
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
    for handler in original_handlers:
        root_logger.addHandler(handler)
    root_logger.setLevel(original_level)


def test_configure_logging_falls_back_to_console_when_log_dir_unwritable(
    tmp_path: Path,
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permission bits")

    unwritable_parent = tmp_path / "readonly"
    unwritable_parent.mkdir()
    unwritable_parent.chmod(0o500)
    log_dir = unwritable_parent / "logs"

    cfg = DictConfig(
        {"logging": {"level": "INFO", "log_dir": str(log_dir), "log_file": "train.log"}}
    )

    try:
        configure_logging(cfg)  # must not raise
    finally:
        unwritable_parent.chmod(0o700)

    root_logger = logging.getLogger()
    handler_types = [type(h).__name__ for h in root_logger.handlers]
    assert "FileHandler" not in handler_types
    assert "StreamHandler" in handler_types


def test_configure_logging_writes_file_handler_when_log_dir_writable(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    cfg = DictConfig(
        {"logging": {"level": "INFO", "log_dir": str(log_dir), "log_file": "train.log"}}
    )

    configure_logging(cfg)

    root_logger = logging.getLogger()
    handler_types = [type(h).__name__ for h in root_logger.handlers]
    assert "FileHandler" in handler_types
    assert (log_dir / "train.log").exists()
