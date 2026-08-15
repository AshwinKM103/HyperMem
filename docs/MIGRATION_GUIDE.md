# Migration Guide

Audience: developers maintaining code that depends on HyperMem, or extending code that predates
the refactor and still shows the old patterns. This documents what changed in Phases 2A, 2B, 3,
and 4B, so you can recognize the old pattern in a diff and know what to replace it with.

There are no removed public functions in this refactor — everything below is an additive or
in-place change. No deprecation timeline is needed because nothing was deprecated; old call sites
that weren't touched still work exactly as before.

## Print Statements → Logging (Phase 2B)

**Before:**
```python
print(f"Processing conversation {conv_id}...")
print(f"  Extracted {len(facts)} facts")
print(f"ERROR: extraction failed for {conv_id}: {e}")
```

**After:**
```python
from hypermem.utils.logger import StructuredLogger

logger = StructuredLogger(__name__)
logger.info("Processing conversation", task_id=conv_id)
logger.info("Extracted facts", task_id=conv_id, fact_count=len(facts))
logger.error("Extraction failed", task_id=conv_id, exc_info=True)
```

413 `print()` call sites were converted across the codebase this way. The remaining `print()`
occurrences in the tree today are intentional and out of scope: docstring examples
(`>>> print(fact.to_text())`), README code samples, and one `rich.Console` progress display in
`stage1_memory_extraction.py` used for an interactive terminal progress bar rather than logging.

**Why**: plain `print()` output can't be filtered by level, can't be redirected to structured log
aggregation, and doesn't carry correlation context (`task_id`, `stage`). See
[LOGGING.md](LOGGING.md) for the full API.

**If you're updating old code that still uses `print()`** (a pre-Phase-2B file, or new code you're
writing): replace with `StructuredLogger(__name__)` and pass identifying values as keyword
arguments rather than interpolating them into the message string — this keeps messages
greppable/filterable independent of the specific IDs involved.

## `sys.path.insert()` → Proper Imports (Phase 2A)

**Before** (each stage script mutated its own import path so `hypermem` would resolve when run as
a bare script):
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from hypermem.config import ExperimentConfig
```

**After**: stages are invoked as modules (`python -m hypermem.main.stageN_...`), which resolves
imports through the normal package structure with no path mutation needed. See
`hypermem/main/eval.py::run_stage()`:

```python
# Run the stage as a module (python -m hypermem.main.stageN...), inheriting
# env vars. Using -m (rather than a bare script path) means the stage's own
# imports resolve via the installed/repo-root package structure, with no
# need for the stage file to mutate sys.path itself.
subprocess.run(
    [sys.executable, "-m", module_name],
    cwd=str(EVAL_DIR.parent.parent),
    env=os.environ.copy(),
    check=True,
)
```

`hypermem/pipeline/runner.py::PipelineRunner` follows the same convention — stage scripts are
invoked as subprocesses and never imported directly, so they don't need `sys.path` tricks either
way.

**If you're writing a new script that needs to run standalone**: don't add `sys.path.insert()`.
Either invoke it via `python -m hypermem.main.your_script` from the repo root, or install the
package in editable mode (`pip install -e .`) so `hypermem` is importable normally.

## Configuration Access

No breaking change here — `ExperimentConfig` (env-var driven) is unchanged and remains the primary
surface every stage script imports:
```python
from hypermem.config import ExperimentConfig
top_k = ExperimentConfig.retrieval_config["topic_top_k"]
```

**What's new**: `hypermem/config/schema.py::HyperMemConfig`, a typed Hydra dataclass schema, was
added *alongside* `ExperimentConfig` for the structured orchestration path
(`hypermem.pipeline.runner.PipelineRunner`). The module docstring is explicit that "the schema is
independent of `hypermem/config/__init__.py`... the two coexist, and code importing
`from hypermem.config import ExperimentConfig` is unaffected." Use `HyperMemConfig`/Hydra
composition only if you're building on `PipelineRunner`; otherwise keep using `ExperimentConfig`
directly, as before. See [CONFIGURATION.md](CONFIGURATION.md) for how the two surfaces map to each
other.

Magic-number literals that used to be inlined at call sites (e.g. `0.6` for a topic-match
threshold, `256` for embedding batch size) were also centralized into
`hypermem/config/constants.py` (Phase 2A/3). If you see a raw numeric literal in `extractors/` or
`main/` doing something that looks like a threshold or retry count, check
`hypermem/config/constants.py` first — it may already have a named constant for it, with the
original source location documented in a comment.

## Large Function Refactoring — `hierarchical_retrieval` Breakdown

`hierarchical_retrieval()` in `hypermem/main/stage4_hypergraph_retrieval.py` is still the single
entry point for stage 4 retrieval, but the graph-traversal logic it used to inline was extracted
into two named, independently testable functions:

- `get_connected_episodes(topic_ids: set[str], hypergraph: dict) -> dict[str, float]` — walks
  `episode_hyperedges` to find episodes connected to a set of retrieved topics, returning
  `{episode_id: weight}`.
- `get_connected_facts(episode_ids: set[str], hypergraph: dict) -> dict[str, tuple[float, str]]` —
  same pattern one level down, returning `{fact_id: (weight, relation_type)}`.

`hierarchical_retrieval()` now calls these instead of inlining the traversal loops. If you were
previously reading or copying the inline loop logic from inside `hierarchical_retrieval`, call
these functions directly instead — they're independently unit-testable and don't require
constructing the full retrieval context.

## Nested Loop Extraction (Phase 4B)

Five (plus two closely related retrieval helpers above) previously inline nested loops were
extracted into named, single-purpose private functions. Same call site, same behavior — the
extraction is purely structural, done to make each loop independently readable and testable.

| Function | File | Replaces inline loop in |
|---|---|---|
| `_build_message_from_locomo_entry()` | `stage1_memory_extraction.py:58` | LoCoMo raw-data loading — builds one normalized message dict per session entry (timestamp computation, speaker ID assignment, image caption folding) |
| `_merge_topics_into_map()` | `stage2_hypergraph_extraction.py:415` | Topic extraction — merges newly extracted topics into the running deduplicated map |
| `_merge_episode_hyperedges_into_map()` | `stage2_hypergraph_extraction.py:423` | Same stage — merges episode-hyperedge extraction results into the running map |
| `_accumulate_token_stats_for_conversation()` | `stage2_hypergraph_extraction.py:962` | Token-usage accounting — folds one conversation's per-stage token counts into running totals |
| `_count_run_judgments()` | `stage6_eval.py:349` | LLM-judge scoring — counts correct/total judgments for one evaluation round across all response groups |

**Before** (illustrative — `_count_run_judgments`'s logic previously inline in the summary-printing
loop):
```python
correct_count = 0
total_count = 0
for group in all_grades.values():
    for response in group:
        if judgment_key in response["llm_judgments"]:
            if response["llm_judgments"][judgment_key]:
                correct_count += 1
            total_count += 1
# ... repeated for every judgment_key, inline, in the caller
```

**After:**
```python
def _count_run_judgments(all_grades: dict, judgment_key: str) -> tuple[int, int]:
    """Count correct and total judgments for one evaluation round across all groups."""
    correct_count = 0
    total_count = 0
    for group in all_grades.values():
        for response in group:
            if judgment_key in response["llm_judgments"]:
                if response["llm_judgments"][judgment_key]:
                    correct_count += 1
                total_count += 1
    return correct_count, total_count

# caller:
correct, total = _count_run_judgments(all_grades, "judgment_3")
```

**If you're extending one of these stages**: prefer adding a new named helper over adding another
inline loop, even for a one-off. The pattern established here is one loop, one function, one
docstring describing what it accumulates/merges and why — not a strict rule enforced by CI, but
the convention this refactor set.

## Utilities Consolidation

If you're writing new code that:
- maps an async function over a list with bounded concurrency → use
  `hypermem.utils.async_utils.process_with_semaphore` instead of hand-rolling a semaphore closure
  (unless you need per-item progress-bar/thread-pool interleaving — see the module's documented
  exception list in [UTILITIES_API.md](UTILITIES_API.md#hypermemutilsasync_utilspy-new--phase-3)).
- loads/writes JSON artifacts with a safe-fallback or crash-safe-write requirement → use
  `hypermem.utils.file_io.safe_json_load` / `atomic_json_save` instead of raw `open()`+`json.load`.
- serializes a plain dataclass graph to/from a dict → use `hypermem.utils.serialization.to_dict` /
  `from_dict`, not a hand-written recursive converter (pydantic models still use their own
  `model_dump`/model constructors — this is for plain dataclasses).
- validates a value at a data-loading or config boundary → use the checks in
  `hypermem.utils.validation` instead of an ad-hoc `if not x: raise ValueError(...)`.

None of this is retroactive: existing call sites using the old inline patterns were deliberately
left alone (each module's docstring says so explicitly) to avoid risking behavior changes without
test coverage. Only touch them if you're already modifying the surrounding function for another
reason.

## Deprecation Timeline

No functions were deprecated in this refactor. If a future change deprecates something in
`hypermem.utils` or `hypermem.config`, it will be documented here with:
- the deprecated symbol and its replacement,
- the release/date deprecation was introduced,
- the planned removal release/date.
