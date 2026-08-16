# Development Guide

Audience: developers contributing to HyperMem. For environment/config reference material see
[SETUP.md](../SETUP.md) (root) and [CONFIGURATION.md](CONFIGURATION.md); this doc focuses on the
day-to-day workflow.

## Environment Setup

From the C-AIMMS repository root:

```bash
conda activate caimms  # or: conda create -n caimms python=3.11.15 && conda activate caimms
pip install -e '.[hypermem]'

# One-time convenience setup: creates .env.local with sensible defaults
cd HyperMem
bash scripts/setup_local.sh
```

Create a `.env.local` in HyperMem with `OPENROUTER_API_KEY` (or point `VLLM_BASE_URL` at a locally
served model). Full variable reference: [CONFIGURATION.md](CONFIGURATION.md).

## Running Tests Locally

```bash
pytest tests/                     # full suite
pytest tests/ -v                  # verbose
pytest tests/test_config.py -v    # single file
make test                         # via Makefile (same as pytest tests/)
```

Existing test files (`tests/`) mirror the areas touched by this refactor and are a good starting
point for characterization-test patterns:

| Test file                                                                                   | Covers                                          |
| ------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `test_checkpoint_manager.py`                                                                | `hypermem/pipeline/checkpoint_manager.py`       |
| `test_config.py`                                                                            | `hypermem/config/__init__.py::ExperimentConfig` |
| `test_logging_utils.py`                                                                     | `hypermem/pipeline/logging_utils.py`            |
| `test_stage1_should_wait.py`                                                                | Stage 1 boundary-detection logic                |
| `test_stage3_bm25_indexing_mode.py`                                                         | Stage 3 `bm25_indexing_mode` behavior           |
| `test_stage4_bm25_corpus.py`, `test_stage4_rerank_field.py`, `test_stage4_weight_fusion.py` | Stage 4 retrieval variants                      |
| `test_topic_extractor_match_threshold.py`                                                   | `TOPIC_MATCH_CONFIDENCE_THRESHOLD` behavior     |

Run tests before every commit and before pushing to a shared branch — this repo has no CI
configuration checked in as of this writing (no `pyproject.toml`/CI workflow found at the repo
root), so a failing local run is the only signal until that's added.

## Code Style Conventions

- **Naming**: `snake_case` for variables/functions, `PascalCase` for classes,
  `UPPER_SNAKE_CASE` for true constants — matches `.claude/rules/naming.md` at the workspace root
  and `CONTRIBUTING.md`.
- **Formatting/linting**: `ruff`, via `make lint` (check) and `make format` (auto-fix). No
  `black`/`flake8` despite older references in `SETUP.md`'s "Code Quality" section — `ruff` is the
  current, Makefile-integrated tool; treat the `black`/`flake8` commands there as stale.
- **Function size**: keep functions focused and under ~40 lines; if a nested loop or block is
  doing one identifiable thing, extract it to a named helper function with a one-line docstring —
  see [MIGRATION_GUIDE.md](MIGRATION_GUIDE.md#nested-loop-extraction-phase-4b) for the pattern this
  refactor established (e.g. `_count_run_judgments`, `get_connected_episodes`).
- **Type hints**: required on new public functions — every function referenced in
  [UTILITIES_API.md](UTILITIES_API.md) has full type hints; match that standard for new code.
- **Docstrings**: Google-style, with `Args`/`Returns`/`Raises` sections for anything public. See
  `hypermem/utils/file_io.py` or `hypermem/config/schema.py` for the house style — the schema
  module in particular documents non-obvious defaults and _why_ a value was chosen, not just what
  it is.
- **Logging, not print**: use `StructuredLogger`, never bare `print()`, in pipeline code — see
  [LOGGING.md](LOGGING.md).

## Type Checking

```bash
mypy hypermem/ --ignore-missing-imports
```

There is no `mypy.ini`/`pyproject.toml` `[tool.mypy]` section checked into the repo as of this
writing, so `--ignore-missing-imports` is required to avoid failures on untyped third-party
dependencies (e.g. `rank_bm25`, `hydra`). If you add a `mypy` config, prefer per-module strictness
overrides for `hypermem/utils/` and `hypermem/config/` first — those modules already carry full
type hints and are the cheapest place to turn on strict checking without a large cleanup pass.

## Debugging Techniques

- **Verbose logging**: `export HYPERMEM_LOG_LEVEL=DEBUG` before running any stage. See
  [LOGGING.md](LOGGING.md) for filtering/searching structured output.
- **JSON logs for grep/jq-based tracing**: `export HYPERMEM_LOG_FORMAT=json`, then filter by
  `task_id`/`metadata` fields — see [LOGGING.md](LOGGING.md#debugging-with-logs).
- **Dry-run scripts**: `bash scripts/train_baseline.sh --dry-run` previews what a training script
  will do without executing it.
- **Stage isolation**: run a single stage directly to narrow down where a bug lives:
  ```bash
  python -m hypermem.main.stage4_hypergraph_retrieval
  ```
  or use the orchestrator's stage selection:
  ```bash
  python -m hypermem.main.eval --stages 4
  ```
- **Inspect intermediate artifacts**: every stage writes to `results/<experiment_name>/` — read
  `hypergraphs/*.json`, `search_results.json`, etc. directly, or use
  `Hypergraph.validate_bidirectional_links()` to check a loaded hypergraph's internal consistency
  (`hypermem/structure.py`):
  ```python
  from hypermem.structure import Hypergraph
  import json

  data = json.loads(open("results/exp/hypergraphs/conv_001.json").read())
  hg = Hypergraph.from_dict(data)
  errors = hg.validate_bidirectional_links()
  if errors:
      print(errors)  # dict of error-type -> list of descriptions; empty dict = consistent
  ```
- **Checkpoints**: `hypermem/pipeline/checkpoint_manager.py` writes one JSON file per stage under
  `<experiment_dir>/.checkpoints/stage_<n>.json`; inspect these directly to see whether a stage
  reported success, and its recorded metrics/artifact paths, without re-running it.

## Common Development Tasks

### Adding a new stage

1. Create `hypermem/main/stageN_your_stage.py` following the existing stage scripts' shape: read
   config from `hypermem.config.ExperimentConfig`, use `StructuredLogger`, write output under
   `ExperimentConfig.experiment_dir()`.
2. Register it in `hypermem/main/eval.py::get_stage_info()` (module path + description).
3. If it should also be runnable through the structured orchestrator, add an entry to
   `STAGE_INFO` in `hypermem/pipeline/runner.py` and extend `StageToggleConfig` in
   `hypermem/config/schema.py` with a new toggle field.
4. Add a characterization test under `tests/` before changing any existing stage's output format
   that your new stage depends on.

### Adding a new LLM provider

1. Implement a class satisfying the `LLMProvider` Protocol (`hypermem/llm/protocol.py`):
   `async generate(...)`, `async test_connection()`, `__repr__`. No base class needed — this is
   structural typing.
2. Register it in the factory switch in `hypermem/llm/llm_provider.py::LLMProvider.__init__`
   (currently only `"openai"` is supported; add a new `elif provider_type == "your_provider":`
   branch).
3. If the provider needs new config fields (base URL, extra headers), add them to
   `ExperimentConfig.llm_config` (env-var driven) and, if it should be selectable via Hydra, to
   `LLMProviderConfig` in `hypermem/config/schema.py`.
4. Model `openai_provider.py::OpenAIProvider` as the reference implementation — it already handles
   retries, `extra_body`, and `response_format` passthrough per the Protocol contract.

### Implementing a new extractor

1. Create `hypermem/extractors/my_extractor.py`.
2. Follow the existing extractors' request/result dataclass pattern (e.g.
   `TopicExtractRequest`/`TopicExtractResult` in `topic_extractor.py`) rather than passing loose
   positional arguments.
3. Add the new symbols to `hypermem/extractors/__init__.py`'s imports and `__all__` — this is the
   intended public import surface (`from hypermem.extractors import MyExtractor`).
4. Add tests under `tests/test_my_extractor.py`.
5. Wire it into the relevant `hypermem/main/stageN_*.py` if it's meant to run as part of the
   pipeline.

### Running the full pipeline

```bash
# Full pipeline, stages 1-6
python -m hypermem.main.eval

# Subset of stages
python -m hypermem.main.eval --stages 4 5 6
python -m hypermem.main.eval --start 4          # from stage 4 onward
python -m hypermem.main.eval --end 3            # up to stage 3

# Via Make (baseline = stages 1-5)
make train-baseline
make eval-latest
```

### Creating characterization tests

Before refactoring an existing function whose exact output format matters (retrieval scoring,
serialization, anything another stage reads back), lock in current behavior first:

```python
# tests/test_stage4_characterization.py
import json
from pathlib import Path

from hypermem.main.stage4_hypergraph_retrieval import get_connected_episodes

def test_get_connected_episodes_matches_known_hypergraph():
    hypergraph = json.loads(Path("tests/fixtures/small_hypergraph.json").read_text())
    result = get_connected_episodes({"topic_1"}, hypergraph)
    # Assert against a value captured from the current (pre-change) behavior,
    # not a value you believe is "correct" — that's the point of a
    # characterization test: catch unintended behavior changes, not verify
    # correctness against a spec.
    assert result == {"episode_1": 1.0, "episode_2": 0.7}
```

This mirrors the reasoning already in `hypermem/utils/async_utils.py`'s docstring for why the
bespoke semaphore closures in stages 3/4/6 weren't migrated to `process_with_semaphore`: without
characterization tests, a refactor of behavior with no test coverage risks a silent regression
that nothing catches. Write the test first, then refactor.
