# Configuration Guide

Audience: operations, DevOps, and anyone running HyperMem experiments who needs to know what to
set and what it does, without reading the source.

HyperMem has **two configuration surfaces that coexist** (see
[ARCHITECTURE.md](ARCHITECTURE.md#configuration-has-two-parallel-surfaces-that-coexist) for why):

1. `ExperimentConfig` (`hypermem/config/__init__.py`) — environment-variable driven, read by every
   stage script directly. This is the surface you configure for almost all day-to-day runs.
2. `HyperMemConfig` (`hypermem/config/schema.py`) — a typed Hydra dataclass schema, used by
   `hypermem.pipeline.runner.PipelineRunner` for structured, checkpointed orchestration.
   `PipelineRunner` translates its fields back into the same `HYPERMEM_*` environment variables
   `ExperimentConfig` reads, so both surfaces always resolve to the same experiment directory.

If you are not using `PipelineRunner`/Hydra composition, you only need surface 1.

## Environment Variables Reference

All variables are read once, at `hypermem.config` import time. Setting them after the pipeline
has started has no effect on that process (subprocess-based stages re-read the environment fresh
on each invocation, so this only matters within a single long-running process).

| Variable                          | Type                                     | Default                     | Consumed by                                                                                                                                                         |
| --------------------------------- | ---------------------------------------- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `HYPERMEM_EXPERIMENT_NAME`        | str                                      | `"HyperMem-v3"`             | `ExperimentConfig.experiment_name` — prefix for `results/<name>/`; a descriptive suffix (aggregation type, retrieval type, rerank config) is appended automatically |
| `HYPERMEM_BM25_INDEXING_MODE`     | `"pooled"` \| `"per_level"`              | `"pooled"`                  | Stage 3: whether BM25 is one shared index or one per node type                                                                                                      |
| `HYPERMEM_FUSE_HYPEREDGE_WEIGHTS` | bool (`"true"`/`"false"`)                | `false`                     | Stage 4: whether hyperedge importance weights are multiplied into retrieval scores                                                                                  |
| `HYPERMEM_INITIAL_CANDIDATES`     | int                                      | `100`                       | Stage 4: candidate pool size before RRF fusion                                                                                                                      |
| `HYPERMEM_TOPIC_TOP_K`            | int                                      | `10`                        | Stage 4: topics kept after fusion/reranking (k^T; paper uses 15)                                                                                                    |
| `HYPERMEM_EPISODE_TOP_K`          | int                                      | `10`                        | Stage 4: episodes kept (k^E; paper uses 25)                                                                                                                         |
| `HYPERMEM_FACT_TOP_K`             | int                                      | `30`                        | Stage 4: facts kept (k^F; paper uses 30)                                                                                                                            |
| `HYPERMEM_USE_RERANKER`           | bool                                     | `true`                      | Stage 4: whether to apply the reranker to the final candidate set                                                                                                   |
| `EMBEDDING_BASE_URL`              | str (URL)                                | `http://localhost:11810/v1` | `EmbeddingProvider` endpoint                                                                                                                                        |
| `RERANKER_BASE_URL`               | str (URL)                                | `http://localhost:12810`    | `RerankerProvider` endpoint                                                                                                                                         |
| `VLLM_BASE_URL`                   | str (URL)                                | `http://localhost:8000/v1`  | Local vLLM LLM endpoint (`llm_config["vllm"]`)                                                                                                                      |
| `OPENROUTER_API_KEY`              | str                                      | `""`                        | `llm_config["openai"/"gemini"]` and `judge_llm_config`; **required** unless using local vLLM                                                                        |
| `HYPERMEM_DATA_DIR`               | str (path)                               | `./data`                    | Input dataset directory (README/SETUP convention; not read by `ExperimentConfig` itself — set `HYPERMEM_DATASET_PATH` to override the dataset file directly)        |
| `HYPERMEM_LOG_LEVEL`              | `"DEBUG"`\|`"INFO"`\|`"WARN"`\|`"ERROR"` | `"INFO"`                    | `StructuredLogger` — see [LOGGING.md](LOGGING.md)                                                                                                                   |
| `HYPERMEM_LOG_FORMAT`             | `"console"`\|`"json"`                    | `"console"`                 | `StructuredLogger` output format — see [LOGGING.md](LOGGING.md)                                                                                                     |
| `TZ`                              | IANA timezone name                       | `"Asia/Shanghai"`           | `hypermem.utils.datetime_utils.get_timezone()` — affects all timestamp formatting                                                                                   |

Never commit secrets. `OPENROUTER_API_KEY` belongs in a `.env` file (already gitignored) or your
shell environment, never in a config YAML — `LLMProviderConfig` (the Hydra schema) enforces this
by only ever storing the _name_ of the env var to read (`api_key_env`), never the key itself.

## Configuration File Format

### `.env` (repository root, gitignored)

```bash
# Required unless using local vLLM exclusively
OPENROUTER_API_KEY=sk-...

# Optional: point at locally served models instead of a hosted API
EMBEDDING_BASE_URL=http://localhost:11810/v1
RERANKER_BASE_URL=http://localhost:12810
VLLM_BASE_URL=http://localhost:8000/v1
```

### Hydra YAML (structured orchestration path)

A config composed with `- hypermem_schema` in its `defaults:` list validates against
`HyperMemConfig` and rejects unknown keys. Example:

```yaml
# config/experiment/high_recall.yaml
defaults:
  - hypermem_schema

experiment:
  experiment_name: "HighRecall"
  dataset_path: "data/locomo10.json"
  num_conv: 10

llm_provider:
  provider: "openai"
  model: "gpt-4.1-mini-2025-04-14"
  base_url: "https://openrouter.ai/api/v1"
  api_key_env: "OPENROUTER_API_KEY"
  temperature: 0.0
  max_tokens: 16384

stages:
  stage1_memory_extraction: false # reuse existing episodes/
  stage2_hypergraph_extraction: false
  stage3_hypergraph_index: false
  stage4_hypergraph_retrieval: true
  stage5_response: true
  stage6_eval: true

logging:
  level: "DEBUG"
  json_format: false
  log_dir: "logs"
  wandb_enabled: false
```

Compose and inspect it:

```python
from hydra import compose, initialize_config_dir
from hypermem.config.schema import HyperMemConfig  # registers the schema on import

with initialize_config_dir(config_dir="/abs/path/hypermem/config", version_base=None):
    cfg = compose(config_name="config", overrides=["experiment=high_recall"])

print(cfg.stages.stage4_hypergraph_retrieval)  # True
```

## Configuration Constants Reference (`hypermem/config/constants.py`)

These are compile-time defaults, not environment-overridable (unless a constant is explicitly
wired into an `_env_*` read in `ExperimentConfig` — check the "Consumed by" column above first).
Centralized during Phase 2A/3 to replace magic numbers previously scattered across
`extractors/` and `main/`.

| Constant                                                               | Value              | Purpose                                                                         |
| ---------------------------------------------------------------------- | ------------------ | ------------------------------------------------------------------------------- |
| `DEFAULT_EXTRACTION_CONFIDENCE`                                        | `0.8`              | Confidence assigned when the LLM doesn't report one                             |
| `HIGH_EXTRACTION_CONFIDENCE`                                           | `0.9`              | Threshold for filtering low-quality extractions                                 |
| `TOPIC_MATCH_CONFIDENCE_THRESHOLD`                                     | `0.6`              | Minimum similarity to merge into an existing topic rather than create a new one |
| `TOPIC_MATCH_BATCH_SIZE`                                               | `10`               | Topics per LLM topic-matching call                                              |
| `EMBEDDING_BATCH_SIZE`                                                 | `256`              | Texts per embedding API call during index building                              |
| `NODE_EMBEDDING_UPDATE_WEIGHT`                                         | `0.5`              | λ in `h'_v = h_v + λ · Agg(h_e)` (hyperedge → node embedding fusion)            |
| `DEFAULT_INITIAL_CANDIDATES`                                           | `100`              | Candidates pulled before reranking                                              |
| `DEFAULT_TOPIC_TOP_K` / `DEFAULT_EPISODE_TOP_K` / `DEFAULT_FACT_TOP_K` | `10` / `10` / `30` | Per-type top-k at retrieval                                                     |
| `MAX_DISPLAY_LENGTH_FACT`                                              | `1500`             | Characters shown in debug/log output before truncation                          |
| `MAX_DISPLAY_LENGTH_TOPIC`                                             | `1000`             | Same, for topic text                                                            |
| `DEFAULT_SERVICE_MAX_RETRIES`                                          | `10`               | Retry budget for embedding/reranker/LLM calls                                   |
| `CONV_EPISODE_EXTRACTION_MAX_RETRIES`                                  | `3`                | Lighter retry budget for episode extraction calls                               |
| `GRADER_MAX_RETRIES`                                                   | `5`                | Retry budget for the LoCoMo LLM-judge call                                      |
| `RESPONSE_MAX_TOKENS`                                                  | `4096`             | Max tokens for stage 5 answer generation                                        |
| `LLM_MAX_TOKENS_DEFAULT`                                               | `16384`            | Max tokens for OpenAI/Gemini configs                                            |
| `LLM_MAX_TOKENS_VLLM`                                                  | `20000`            | Max tokens for the local vLLM config (larger context budget)                    |
| `DEFAULT_MAX_CONCURRENT_REQUESTS`                                      | `10`               | Semaphore bound for concurrent external calls                                   |
| `DEFAULT_NUM_CONVERSATIONS`                                            | `10`               | Conversations processed when no explicit count given                            |

Not every magic number in the codebase has been migrated here — only values verified during the
Phase 2A pass. Add new literals here as you touch the surrounding code, rather than leaving them
inline (`hypermem/config/constants.py` docstring).

## Paper Defaults

These are the default values in the code and match the configuration specified in the paper
(HyperMem at ACL 2026). All values can be overridden via environment variables (see Tuning
Recommendations below).

| Parameter                        | Source                                            | Default Value | Env Variable                                   |
| -------------------------------- | ------------------------------------------------- | ------------- | ---------------------------------------------- |
| λ (node embedding update weight) | `hypermem/config/constants.py:52`                 | 0.5           | (not overridable via env; edit `constants.py`) |
| k^T (topic top-k)                | `hypermem/config/constants.py:62`                 | 15            | `HYPERMEM_TOPIC_TOP_K`                         |
| k^E (episode top-k)              | `hypermem/config/constants.py:63`                 | 25            | `HYPERMEM_EPISODE_TOP_K`                       |
| k^F (fact top-k)                 | `hypermem/config/constants.py:64`                 | 30            | `HYPERMEM_FACT_TOP_K`                          |
| Reranker enabled                 | `hypermem/config/config.yaml:57`                  | true          | `HYPERMEM_USE_RERANKER`                        |
| Initial candidates               | `hypermem/config/constants.py:56`                 | 100           | `HYPERMEM_INITIAL_CANDIDATES`                  |
| Hyperedge aggregation            | `hypermem/config/__init__.py:~105`                | "sum"         | (not overridable via env)                      |
| RRF k                            | `hypermem/main/stage4_hypergraph_retrieval.py:54` | 60            | (not overridable via env)                      |

**Known gotchas**: The `alpha` parameter in `stage3_hypergraph_index.py:850` has a function-signature
default of `1.0`, but it is overridden by `config.node_emb_update_weight` (0.5) at runtime via
`getattr(...)` at line ~1046 — always trust the config value, not the function signature.

## Stage-Specific Configuration

| Stage          | Key settings                                                                                   | Notes                                                                                                                                                           |
| -------------- | ---------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1 (extraction) | `dataset_path`, `num_conv`                                                                     | `num_conv` controls how many conversations are read; lower for fast partial runs                                                                                |
| 2 (hypergraph) | `hyperedge_emb_aggregate_type` (`"sum"`\|`"mean"`), `TOPIC_MATCH_CONFIDENCE_THRESHOLD`         | `"sum"` emphasizes hub nodes; paper uses `"sum"`                                                                                                                |
| 3 (indexing)   | `bm25_indexing_mode`, `EMBEDDING_BATCH_SIZE`, `node_emb_update_weight` (λ)                     | See [Paper Defaults](#paper-defaults) section above for exact paper values                                                                                      |
| 4 (retrieval)  | `retrieval_config` (`initial_candidates`, `*_top_k`), `use_reranker`, `fuse_hyperedge_weights` | `adaptive_retrieval_config` provides per-question-type overrides (`factual`/`temporal`/`reasoning`/`commonsense`/`default`) — see `hypermem/config/__init__.py` |
| 5 (response)   | `answer_type` (`"cot"`), `llm_service`, `llm_config[...]`                                      | `RESPONSE_MAX_TOKENS` caps output length                                                                                                                        |
| 6 (eval)       | `judge_llm_config`, `GRADER_MAX_RETRIES`                                                       | Judge runs 3 rounds per question by convention (`main/stage6_eval.py`)                                                                                          |

## Tuning Recommendations

- **Faster iteration, lower cost**: disable reranking (`HYPERMEM_USE_RERANKER=false`), reduce
  `HYPERMEM_INITIAL_CANDIDATES`, or start from stage 4 to skip re-extraction/re-indexing.
- **Higher recall / accuracy**: raise `HYPERMEM_TOPIC_TOP_K`, `HYPERMEM_EPISODE_TOP_K`,
  `HYPERMEM_FACT_TOP_K` — expect proportionally higher LLM/embedding cost and latency.
- **Reproducing the paper**: do not change `node_emb_update_weight` (0.5) or
  `hyperedge_emb_aggregate_type` (`"sum"`) — see the [Paper Defaults](#paper-defaults) table above
  for the full checklist. Known gotchas: the `alpha` function-signature default of `1.0` is
  overridden by the config default of `0.5` at runtime — always use the config-driven value.
- **Memory pressure**: reduce `EMBEDDING_BATCH_SIZE` or `HYPERMEM_INITIAL_CANDIDATES`; process
  fewer conversations at once (`num_conv`).
- **Concurrency**: `DEFAULT_MAX_CONCURRENT_REQUESTS` (10) bounds in-flight external calls via
  `hypermem.utils.async_utils.process_with_semaphore`; raise it only if the backing LLM/embedding
  service can sustain the higher rate.

## Example Configurations

**Local development, fast feedback, no reranking:**

```bash
export HYPERMEM_EXPERIMENT_NAME="dev-fast"
export HYPERMEM_USE_RERANKER=false
export HYPERMEM_INITIAL_CANDIDATES=50
export HYPERMEM_LOG_LEVEL=DEBUG
python -m hypermem.main.eval --start 4
```

**Paper-reproduction run:**

```bash
export HYPERMEM_EXPERIMENT_NAME="HyperMem-v3"
export HYPERMEM_USE_RERANKER=true
export HYPERMEM_INITIAL_CANDIDATES=100
export HYPERMEM_TOPIC_TOP_K=15
export HYPERMEM_EPISODE_TOP_K=25
export HYPERMEM_FACT_TOP_K=30
python -m hypermem.main.eval
```

**CI / production, structured logs:**

```bash
export HYPERMEM_LOG_FORMAT=json
export HYPERMEM_LOG_LEVEL=INFO
python -m hypermem.main.eval
```
