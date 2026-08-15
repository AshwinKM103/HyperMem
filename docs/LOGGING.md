# Logging Guide

Audience: developers writing or debugging HyperMem code, and DevOps operating it in CI/production.

Phase 2B of the refactor replaced 413 bare `print()` calls across the codebase with structured
logging through `hypermem.utils.logger`. Remaining `print(...)` occurrences in the tree are
intentional: docstring examples (`>>> print(fact.to_text())`), READMEs, and one `rich.Console`
progress display in `stage1_memory_extraction.py` used for an interactive progress bar, not
logging.

## Logging Architecture Overview

`hypermem/utils/logger.py` provides two related but distinct APIs:

1. **`get_logger(name)`** — a thin wrapper around `logging.getLogger()` that attaches a
   console handler at INFO level on first use. This is the plain stdlib logger; use it when you
   don't need per-call structured context.
2. **`StructuredLogger`** — the primary API for new code. Wraps a stdlib logger but every call
   site can attach `stage`, `task_id`, and arbitrary `metadata`, which are rendered either as a
   bracketed suffix (console mode) or as top-level JSON fields (JSON mode).

Both write to `stdout` (not `stderr`), so they don't collide with `rich` progress bars or error
streams that some stages also use.

A third piece, `configure_logging(cfg)`, does one-time **root** logger setup (adds a file handler
under `cfg.logging.log_dir`) driven by the Hydra `HyperMemConfig`. It's idempotent — safe to call
more than once — and is separate from the per-module handlers `get_logger`/`StructuredLogger`
attach.

All log messages, regardless of path, pass through `sanitize()`, which redacts
`api_key`/`token`/`password`/`secret`-shaped `key=value` or `key: value` pairs before they reach
any handler:

```python
>>> from hypermem.utils.logger import sanitize
>>> sanitize("calling with api_key=sk-abc123 and user=alice")
'calling with api_key=[REDACTED] and user=alice'
```

## Usage Examples

### Basic

```python
from hypermem.utils.logger import StructuredLogger

logger = StructuredLogger(__name__)
logger.info("Starting stage 1 extraction")
```

### With pipeline context

```python
logger.info(
    "Extracted episode",
    stage="1",
    task_id=task_id,
    metadata={"episode_id": episode.event_id, "turn_count": len(episode.original_data)},
)
```

Extra keyword arguments are folded into `metadata` automatically, so this is equivalent and often
more convenient:

```python
logger.info("Extracted episode", stage="1", conv_id=conv_id, episode_count=3)
```

### Error logging

```python
try:
    result = await llm_provider.generate(prompt)
except LLMError as e:
    logger.error("Fact extraction failed", exc_info=True, task_id=task_id, error=str(e))
    raise
```

`exc_info=True` attaches the full traceback; in JSON mode it appears under the `"exception"` key,
in console mode it's appended by the standard `logging.Formatter` machinery.

### Simple module logger (no structured context needed)

```python
from hypermem.utils.logger import get_logger

logger = get_logger(__name__)
logger.info("Pipeline started")
```

## Log Levels and Conventions

| Level | `StructuredLogger` method | When to use |
|---|---|---|
| DEBUG | `.debug()` | Per-item internal state (e.g. per-episode extraction detail); noisy, off by default |
| INFO | `.info()` | Stage start/end, per-conversation progress, checkpoint saves, business events |
| WARN | `.warn()` | Recoverable issues — a retry, a fallback path, a skipped item |
| ERROR | `.error()` | Failures requiring attention — unhandled exceptions, failed external calls |

Default level is `INFO`, controlled by `HYPERMEM_LOG_LEVEL` (`DEBUG`/`INFO`/`WARN`/`ERROR`).

## Log Output Formats

Controlled by `HYPERMEM_LOG_FORMAT` (`"console"` default, or `"json"`).

**Console** (`_ConsoleContextFormatter`) — human-readable, context appended in brackets:
```
2026-08-15 10:30:45 - hypermem.main.stage1 - INFO - Starting extraction [stage=1 task_id=abc metadata={'n': 3}]
```

**JSON** (`JSONFormatter`) — one JSON object per line, stable field shape:
```json
{"timestamp": "2026-08-15T10:30:45+0000", "level": "INFO", "component": "hypermem.main.stage1", "message": "Starting extraction", "experiment_name": null, "run_id": null, "stage": "1", "task_id": "abc", "metadata": {"n": 3}}
```
`stage`, `task_id`, and `metadata` are only included when present, so plain `get_logger()` output
(which never sets them) keeps a stable, smaller shape. Use JSON in CI and any environment that
ingests logs into a log aggregator; use console for local development.

## Debugging with Logs

**Filter by level** (console mode, grep-based):
```bash
python -m hypermem.main.eval 2>&1 | grep " ERROR "
```

**Filter/query structured fields** (JSON mode, with `jq`):
```bash
export HYPERMEM_LOG_FORMAT=json
python -m hypermem.main.stage4_hypergraph_retrieval 2>&1 \
  | jq -c 'select(.level == "ERROR")'
```

**Trace a single task/conversation** through the pipeline by its `task_id`/`metadata.conv_id`:
```bash
python -m hypermem.main.stage2_hypergraph_extraction 2>&1 \
  | jq -c 'select(.metadata.conv_id == "conv_001")'
```

**Extract a full stack trace** from a JSON log line:
```bash
... | jq -r 'select(.exception) | .exception'
```

**Read from the on-disk log file** written by `configure_logging()` (only active when a
`HyperMemConfig`-shaped config called it — most stage scripts don't, they log to stdout only):
```bash
ls logs/hypermem-*.log
tail -f logs/hypermem-<hash>.log
```

## Understanding Log Output — Field Reference

| Field | Present when | Meaning |
|---|---|---|
| `timestamp` | always (JSON) | `%Y-%m-%dT%H:%M:%S%z`, local process time |
| `level` | always | `DEBUG`/`INFO`/`WARNING`/`ERROR` (stdlib level name) |
| `component` | always | Logger name, typically the module's `__name__` |
| `message` | always | Sanitized log message text |
| `experiment_name` | always (may be `null`) | Set via `logging.LoggerAdapter`/`extra`; `null` unless the caller attaches it |
| `run_id` | always (may be `null`) | Same as above; correlates a run across services |
| `stage` | only via `StructuredLogger` calls that pass it | Pipeline stage number/name, e.g. `"1"` |
| `task_id` | only via `StructuredLogger` calls that pass it | Per-task correlation id (e.g. per-conversation) |
| `metadata` | only via `StructuredLogger` calls that pass it or kwargs | Free-form dict of extra context |
| `exception` | only when `exc_info=True` and an exception is active | Formatted traceback string |

Timestamps are **not** normalized to UTC — they use the process's local time
(`hypermem.utils.datetime_utils` timezone conventions apply to data timestamps, not log
timestamps, which use stdlib `logging`'s `formatTime`).
