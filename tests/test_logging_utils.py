"""
Regression tests for logging configuration and graceful degradation.

This module ensures that configure_logging handles both writable and unwritable
log directories appropriately, falling back to console logging when necessary
without raising errors.

Key test cases:
    - test_configure_logging_falls_back_to_console_when_log_dir_unwritable: Verify graceful degradation when log_dir is unwritable
    - test_configure_logging_writes_file_handler_when_log_dir_writable: Verify file handler creation when log_dir is writable

See also:
    hypermem.pipeline.logging_utils.configure_logging: The logging configuration function being tested
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
from omegaconf import DictConfig

from hypermem.pipeline.logging_utils import configure_logging


@pytest.fixture(autouse=True)
def _restore_root_logger():
    """
    Restore the root logger to its original state after each test.

    This fixture ensures test isolation by restoring all handlers and logging
    level to their pre-test values, preventing test pollution.

    Yields:
        None after restoring root logger state.
    """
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
    """
    Verify that logging falls back to console when log_dir is unwritable.

    When the log directory is unwritable due to permission restrictions,
    configure_logging must not raise an error. Instead, it should gracefully
    degrade to console-only logging, ensuring the system remains operational
    even when file logging is unavailable.

    Args:
        tmp_path: Temporary directory fixture from pytest, used to create a
            read-only directory structure for testing permission handling.

    Raises:
        AssertionError: If FileHandler is present or StreamHandler is missing,
            indicating the fallback to console logging did not occur.

    Example:
        >>> unwritable_parent = tmp_path / "readonly"
        >>> unwritable_parent.mkdir()
        >>> unwritable_parent.chmod(0o500)  # read-only
        >>> log_dir = unwritable_parent / "logs"
        >>> cfg = DictConfig({"logging": {"level": "INFO", "log_dir": str(log_dir)}})
        >>> configure_logging(cfg)  # must not raise
        >>> # Verify only StreamHandler is present
    """
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permission bits")

    unwritable_parent = tmp_path / "readonly"
    unwritable_parent.mkdir()
    # Critical: Set permissions to read-only to trigger graceful degradation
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
    """
    Verify that file handler is created when log_dir is writable.

    When the log directory is writable and accessible, configure_logging
    should create a FileHandler and write log files to the specified location.
    This test ensures the normal (happy path) logging behavior.

    Args:
        tmp_path: Temporary directory fixture from pytest, used to create a
            writable log directory for testing normal logging operation.

    Raises:
        AssertionError: If FileHandler is not present or log file is not created,
            indicating file logging failed when it should have succeeded.

    Example:
        >>> log_dir = tmp_path / "logs"
        >>> cfg = DictConfig({"logging": {"level": "INFO", "log_dir": str(log_dir)}})
        >>> configure_logging(cfg)
        >>> # Verify FileHandler is present and log file exists
        >>> assert (log_dir / "train.log").exists()
    """
    log_dir = tmp_path / "logs"
    cfg = DictConfig(
        {"logging": {"level": "INFO", "log_dir": str(log_dir), "log_file": "train.log"}}
    )

    configure_logging(cfg)

    root_logger = logging.getLogger()
    handler_types = [type(h).__name__ for h in root_logger.handlers]
    assert "FileHandler" in handler_types
    assert (log_dir / "train.log").exists()
