# Utilities API Reference

Audience: developers extending HyperMem. Covers every module in `hypermem/utils/` plus
`hypermem/config/constants.py`. Four of these modules (`async_utils`, `file_io`, `serialization`,
`validation`) are new as of Phase 3 and consolidate patterns that were previously duplicated
inline across `extractors/` and `main/`.

## `hypermem/utils/logger.py`

Full usage guide: [LOGGING.md](LOGGING.md). API summary:

### `get_logger(name: str) -> logging.Logger`
Plain stdlib logger with a console handler at INFO, configured once per name.
```python
from hypermem.utils.logger import get_logger
logger = get_logger(__name__)
logger.info("Pipeline started")
```

### `class StructuredLogger`
```python
StructuredLogger(name: str, level: LogLevel | None = None, json_output: bool | None = None)
```
- `level` defaults from `HYPERMEM_LOG_LEVEL` env var (`"INFO"` if unset).
- `json_output` defaults from `HYPERMEM_LOG_FORMAT` env var (`False`/console if unset).

Methods: `.debug(msg, **kwargs)`, `.info(msg, **kwargs)`, `.warn(msg, **kwargs)`,
`.error(msg, exc_info=False, **kwargs)`. All accept `stage`, `task_id`, `metadata` keyword
arguments plus arbitrary extra kwargs, which are folded into `metadata`.

```python
logger = StructuredLogger(__name__)
logger.info("Extracted fact", stage="2", task_id=conv_id, fact_count=12)
```

### `class LogLevel(Enum)`
`DEBUG`, `INFO`, `WARN`, `ERROR` — mapped onto the corresponding stdlib `logging` levels.

### `sanitize(message: str) -> str`
Redacts `api_key`/`token`/`password`/`secret`-shaped `key=value`/`key: value` pairs. Applied
automatically by both formatters; call directly only if you're building a custom sink.

### `configure_logging(cfg: Any) -> None`
One-time root logger + file handler setup from a `HyperMemConfig`-shaped object. Idempotent.

**Best practice**: use `StructuredLogger` for anything in the pipeline hot path (extraction,
retrieval, generation) so failures are traceable by `task_id`; use `get_logger` for one-off
scripts or module-level diagnostics where you don't need per-call context.

---

## `hypermem/utils/datetime_utils.py`

Timezone-aware datetime helpers with **no external dependencies** (dependency-free by design, per
module docstring). All conversions target the timezone from the `TZ` environment variable
(default `"Asia/Shanghai"`), resolved once at import time via `get_timezone()`.

### `get_now_with_timezone() -> datetime.datetime`
Current time in the configured timezone.
```python
>>> get_now_with_timezone()
datetime.datetime(2026, 8, 15, 20, 17, 41, tzinfo=zoneinfo.ZoneInfo(key='Asia/Shanghai'))
```

### `to_iso_format(dt: datetime.datetime | None) -> str | None`
Serializes a datetime to ISO 8601 with timezone offset; naive datetimes are assumed to already be
in the configured timezone before conversion. Returns `None` for `None` input — this is the
canonical serializer used by `Episode.to_dict()`, `Fact.to_dict()`, `Topic.to_dict()`.
```python
>>> to_iso_format(datetime.datetime(2025, 9, 16, 20, 20, 6, 517301))
'2025-09-16T20:20:06.517301+08:00'
```

### `from_iso_format(create_time: Any, target_timezone: ZoneInfo | None = None) -> datetime.datetime`
Parses a `datetime`, ISO string, or stringifiable value into a timezone-aware `datetime`. **Never
raises** — on any parse failure it logs an error and falls back to
`get_now_with_timezone()`. This fallback-on-error behavior means a malformed timestamp in input
data silently becomes "now" rather than failing the pipeline; check logs for
`"Error converting time"` if timestamps look wrong downstream.
```python
>>> from_iso_format("2025-09-15T13:11:15.588000")
datetime.datetime(2025, 9, 15, 13, 11, 15, 588000, tzinfo=zoneinfo.ZoneInfo(key='Asia/Shanghai'))
```

### `from_timestamp(timestamp: int | float) -> datetime.datetime`
Converts a Unix timestamp to a timezone-aware `datetime`, auto-detecting second vs. millisecond
precision (`>= 1e12` is treated as milliseconds).

### `to_timestamp(dt) -> int` / `to_timestamp_ms(dt) -> int`
Datetime → Unix seconds / milliseconds.

### `to_timestamp_ms_universal(time_value: Any) -> int`
Accepts `int`/`float`/`str`/`datetime`/`None` and normalizes to a millisecond timestamp. Returns
`0` (not an exception) on any failure — treat a `0` result as "unparseable," not as epoch.

**Best practice**: prefer `from_iso_format`/`to_iso_format` over hand-rolled
`datetime.fromisoformat`/`.isoformat()` calls — they guarantee the configured timezone is applied
consistently, which matters for temporal retrieval (`is_temporal_question()` in stage 4).

---

## `hypermem/utils/async_utils.py` (NEW — Phase 3)

### `async process_with_semaphore(items, process_fn, max_concurrent=10, description="Processing") -> List[R]`

```python
async def process_with_semaphore(
    items: List[T],
    process_fn: Callable[[T], Awaitable[R]],
    max_concurrent: int = 10,
    description: str = "Processing",
) -> List[R]: ...
```

Generic bounded-concurrency map: runs `process_fn` over `items` with at most `max_concurrent`
in-flight calls, via an `asyncio.Semaphore`. Returns results in the same order as `items` (uses
`asyncio.gather`, which preserves input order regardless of completion order).

```python
from hypermem.utils.async_utils import process_with_semaphore

async def embed(text: str) -> list[float]:
    return await embedding_provider.embed(text)

vectors = await process_with_semaphore(texts, embed, max_concurrent=20)
```

**Error handling**: `asyncio.gather` (default `return_exceptions=False`) means the first exception
raised by any `process_fn` call propagates immediately and cancels the rest — wrap the call in
`try/except` if partial results on failure are acceptable, or wrap `process_fn` itself to swallow
and log per-item errors if you need all items attempted regardless of individual failures.

**Known limitation** (documented in the module): existing bespoke semaphore closures in
`stage3_hypergraph_index.py`, `stage4_hypergraph_retrieval.py`, and `stage6_eval.py` are
deliberately *not* migrated to this helper — they interleave semaphore-bounded concurrency with
per-item `rich` progress-bar updates (and, in one case, thread-pool dispatch) that have no test
coverage. Prefer this helper for **new** call sites; migrating the existing ones is a separate,
test-covered follow-up.

---

## `hypermem/utils/file_io.py` (NEW — Phase 3)

### `safe_json_load(path: Path, default: Any = None) -> Any`
Loads JSON, returning `default` (not raising) if the file is missing, unreadable, or malformed
(`json.JSONDecodeError` or `OSError`).
```python
from pathlib import Path
from hypermem.utils.file_io import safe_json_load

cache = safe_json_load(Path("results/exp/topics/conv_001.json"), default={})
```

### `atomic_json_save(data: Any, path: Path, indent: int = 2) -> None`
Writes JSON atomically: serializes to a temp file in the same directory as `path`, then
`Path.replace()`s it into place, so concurrent readers never observe a partial write. Creates
parent directories. Cleans up the temp file and re-raises on any write failure.
```python
from hypermem.utils.file_io import atomic_json_save

atomic_json_save({"facts": [...]}, Path("results/exp/facts/conv_001.json"))
```

**Best practice**: use `atomic_json_save` for any artifact another process (a concurrent stage, a
resumed run) might read while it's being written — checkpoints, indices, per-conversation caches.
Plain `json.dump` to the final path risks a reader seeing a truncated file.

---

## `hypermem/utils/serialization.py` (NEW — Phase 3)

### `to_dict(obj: Any) -> Optional[Any]`
Recursively converts an object graph to plain JSON-compatible data: handles `None`, `dict`,
`list`/`tuple`, `Enum` (via `.value`), dataclass instances (via `dataclasses.asdict`), and any
other object exposing `__dict__`. Passes through already-plain values unchanged.
```python
from hypermem.utils.serialization import to_dict
from hypermem.types import Fact

fact = Fact(fact_id="f1", content="...", episode_ids=["e1"], topic_id="t1")
to_dict(fact)  # {'fact_id': 'f1', 'content': '...', ...}
```

### `from_dict(data: Optional[Dict[str, Any]], cls: Type[T]) -> Optional[T]`
Reconstructs a dataclass instance from a plain dict, recursing into nested dataclass fields based
on `cls.__annotations__`. Returns `None` for `None` input. For non-dataclass `cls`, returns `data`
unchanged — use a type-specific reconstructor (e.g. `FactNode.from_fact`) for pydantic models.
```python
from hypermem.utils.serialization import from_dict

fact = from_dict({"fact_id": "f1", "content": "...", "episode_ids": ["e1"], "topic_id": "t1"}, Fact)
```

**Note on scope**: existing bespoke serializers (`serialize_to_json` in
`stage2_hypergraph_extraction.py`, `FactNode.from_fact`/`.to_fact`-style converters) are
intentionally left in place — they encode pydantic `model_dump(mode="json")` and dataclass
default-filling decisions a fully generic helper can't safely replicate. Prefer `to_dict`/`from_dict`
for **new** plain-dataclass serialization; don't replace the existing pydantic-model converters
with it.

---

## `hypermem/utils/validation.py` (NEW — Phase 3)

Dependency-free checks for the recurring "reject empty/wrong-typed/out-of-range input" pattern at
data-loading and config boundaries.

### `validate_not_empty(value: Any, field_name: str) -> None`
Raises `ValueError(f"{field_name} cannot be empty")` if `value` is falsy.

### `validate_type(value: Any, expected_type: type, field_name: str) -> None`
Raises `TypeError` if `value` is not an instance of `expected_type`.

### `validate_range(value: float, min_val: float, max_val: float, field_name: str) -> None`
Raises `ValueError` if `value` is outside `[min_val, max_val]` (inclusive).

### `validate_email(email: str) -> bool`
Returns whether `email` matches a basic pattern (`local@domain.tld`); does not raise.

```python
from hypermem.utils.validation import validate_not_empty, validate_range

def set_topic_top_k(k: int) -> None:
    validate_not_empty(k, "topic_top_k")
    validate_range(k, 1, 100, "topic_top_k")
```

**Scope note**: intended for **new** call sites; existing ad-hoc
`if not x: raise ValueError(...)` checks are left in place unless the enclosing function is
otherwise being touched (module docstring). Don't do a blanket find-and-replace.

---

## `hypermem/config/constants.py`

Centralized magic numbers extracted from `extractors/` and `main/` during Phase 2A/3. Full table
with values and source locations: [CONFIGURATION.md](CONFIGURATION.md#configuration-constants-reference-hypermemconfigconstantspy).

Import individual constants rather than redeclaring the literal:
```python
from hypermem.config.constants import EMBEDDING_BATCH_SIZE, DEFAULT_SERVICE_MAX_RETRIES
```

This module holds only values, never logic — if you find yourself adding a conditional or
computed default here, it belongs in `hypermem/config/__init__.py` instead.
