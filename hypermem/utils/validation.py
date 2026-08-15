"""Common validation helpers for HyperMem.

Small, dependency-free checks for the recurring "reject empty/wrong-typed/out-of-range input"
patterns at data-loading and config boundaries. Intended for new call sites; existing ad-hoc
`if not x: raise ValueError(...)` checks are left in place unless the enclosing function is
otherwise being touched.
"""

from __future__ import annotations

import re
from typing import Any

_EMAIL_PATTERN = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")


def validate_not_empty(value: Any, field_name: str) -> None:
    """Raise ``ValueError`` if ``value`` is falsy (None, "", [], {}, 0, False, ...).

    Args:
        value: Value to check.
        field_name: Name used in the error message.

    Raises:
        ValueError: If ``value`` is falsy.
    """
    if not value:
        raise ValueError(f"{field_name} cannot be empty")


def validate_type(value: Any, expected_type: type, field_name: str) -> None:
    """Raise ``TypeError`` if ``value`` is not an instance of ``expected_type``.

    Args:
        value: Value to check.
        expected_type: Required type.
        field_name: Name used in the error message.

    Raises:
        TypeError: If ``value`` is not an instance of ``expected_type``.
    """
    if not isinstance(value, expected_type):
        raise TypeError(
            f"{field_name} must be {expected_type.__name__}, got {type(value).__name__}"
        )


def validate_range(value: float, min_val: float, max_val: float, field_name: str) -> None:
    """Raise ``ValueError`` if ``value`` is outside ``[min_val, max_val]``.

    Args:
        value: Value to check.
        min_val: Inclusive lower bound.
        max_val: Inclusive upper bound.
        field_name: Name used in the error message.

    Raises:
        ValueError: If ``value`` is outside the allowed range.
    """
    if not (min_val <= value <= max_val):
        raise ValueError(f"{field_name} must be between {min_val} and {max_val}, got {value}")


def validate_email(email: str) -> bool:
    """Return whether ``email`` matches a basic email address pattern.

    Args:
        email: Candidate email address string.

    Returns:
        True if ``email`` looks like a valid email address.
    """
    return bool(_EMAIL_PATTERN.match(email))
