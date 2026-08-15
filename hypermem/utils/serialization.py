"""Generic to_dict/from_dict helpers for HyperMem.

Consolidates the "recursively turn a dataclass/BaseModel/enum graph into plain JSON-compatible
data" pattern (see e.g. ``serialize_to_json`` in
``hypermem/main/stage2_hypergraph_extraction.py``) into a single reusable implementation.

Note: existing bespoke serializers (e.g. ``serialize_to_json``, ``FactNode.from_fact`` /
``to_fact`` style converters) are left in place. They encode format-specific decisions (pydantic
``model_dump(mode="json")``, dataclass field reconstruction with defaults) that a fully generic
``to_dict``/``from_dict`` cannot safely replicate without risking silent data loss; new code
should prefer these helpers, and migrating existing serializers is a separate, test-covered
follow-up.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any, Dict, Optional, Type, TypeVar

T = TypeVar("T")


def to_dict(obj: Any) -> Optional[Any]:
    """Recursively convert an object graph to plain JSON-compatible data.

    Handles ``None``, dicts, lists/tuples, ``Enum`` members (via ``.value``), dataclass
    instances (via ``dataclasses.asdict``), and any other object exposing ``__dict__``.
    Anything else (str, int, float, bool, already-plain values) is returned unchanged.

    Args:
        obj: Object to convert.

    Returns:
        A JSON-serializable representation of ``obj``.
    """
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(item) for item in obj]
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_dict(v) for k, v in asdict(obj).items()}
    if hasattr(obj, "__dict__"):
        return to_dict(obj.__dict__)
    return obj


def from_dict(data: Optional[Dict[str, Any]], cls: Type[T]) -> Optional[T]:
    """Convert a plain dict back into an instance of ``cls``.

    Only supports dataclasses; for any other type the raw ``data`` is returned unchanged
    (callers with non-dataclass domain types should use a type-specific reconstructor, e.g.
    ``FactNode.from_fact``, instead).

    Args:
        data: Dict to convert, or ``None``.
        cls: Target dataclass type.

    Returns:
        An instance of ``cls`` built from ``data``, or ``None`` if ``data`` is ``None``.
    """
    if data is None:
        return None
    if is_dataclass(cls):
        annotations = getattr(cls, "__annotations__", {})
        kwargs = {}
        for key, value in data.items():
            field_type = annotations.get(key)
            if is_dataclass(field_type) and isinstance(value, dict):
                kwargs[key] = from_dict(value, field_type)
            else:
                kwargs[key] = value
        return cls(**kwargs)
    return data
