# HyperMem Configuration Guide

HyperMem is configured through the `ExperimentConfig` class in `hypermem/config.py`. All configuration values can be overridden using environment variables.

## Configuration Overview

The configuration system is organized by processing stage:

- **General**: Experiment naming and dataset selection
- **Stage 2 (Index Building)**: Hypergraph embedding and indexing parameters
- **Stage 3 (Retrieval)**: Retrieval strategy, reranking, and candidate selection
- **Stage 4 (Response Generation)**: LLM model selection and parameters

## Quick Start Examples

### Run with Default Configuration

```bash
python -m hypermem.main.eval
```

Runs the full 6-stage pipeline using default values.

### Override Individual Parameters

```bash
# Disable reranking
export HYPERMEM_USE_RERANKER=false

# Adjust retrieval top-k values
export HYPERMEM_INITIAL_CANDIDATES=150
export HYPERMEM_TOPIC_TOP_K=12
export HYPERMEM_EPISODE_TOP_K=20
export HYPERMEM_FACT_TOP_K=25

# Run stages 4-6 only (skip extraction and indexing)
python -m hypermem.main.eval --start 4
```

### Create Experiment Variant

```bash
# Set a custom experiment name
export HYPERMEM_EXPERIMENT_NAME="my_variant"

# Configure for high-recall retrieval
export HYPERMEM_INITIAL_CANDIDATES=250
export HYPERMEM_TOPIC_TOP_K=15
export HYPERMEM_EPISODE_TOP_K=30
export HYPERMEM_FACT_TOP_K=40

# Run the pipeline
python -m hypermem.main.eval
```

## Configuration Reference

### General Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `HYPERMEM_EXPERIMENT_NAME` | string | `"HyperMem-v3"` | Experiment identifier. Auto-appended with stage-specific suffixes based on retrieval/reranking config. |
| `dataset_path` | string | `data/locomo10.json` | Path to input conversation dataset (JSON format). |
| `num_conv` | integer | `10` | Number of conversations to process (used in some stages). |

### Stage 2: Index Building Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `hyperedge_emb_aggregate_type` | string | `"sum"` | Aggregation function for hyperedge embeddings. Controls how member node embeddings are combined into hyperedge embeddings. |
| `node_emb_update_weight` | float | `0.5` | Weight λ for node embedding updates during propagation. Controls influence of incident hyperedges: `h'_v = h_v + λ·Agg_e(h_e)`. |
| `HYPERMEM_BM25_INDEXING_MODE` | string | `"pooled"` | BM25 corpus construction. Options: `"pooled"` (single index over all nodes), `"per_level"` (separate index per node type). |
| `HYPERMEM_FUSE_HYPEREDGE_WEIGHTS` | boolean | `false` | Whether to fuse hyperedge weights into retrieval scores. When true, applies w^E and w^F to BM25/vector scores at retrieval time. |
| `EMBEDDING_BASE_URL` | string | `http://localhost:11810/v1` | Base URL for embedding service (vLLM or compatible). |
| `embedding_config.model_name` | string | `"Qwen3-Embedding-4B"` | Embedding model name. |
| `embedding_max_retries` | integer | `10` | Maximum retries for embedding requests. |

### Stage 3: Retrieval Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `retrieval_type` | string | `"rrf"` | Retrieval fusion strategy. Options: `"bm25"` (keyword only), `"vector"` (semantic only), `"rrf"` (Reciprocal Rank Fusion). RRF fuses BM25 and dense rankings with `RRF(d) = Σ 1/(k+rank(d))` where k=60. |
| `rerank_type` | string | `"fix"` | Reranking strategy. Options: `"fix"` (fixed top-k), `"ada"` (adaptive per query type). |
| `hypergraph_retrieval_output_type` | string | `"011"` | Specifies output types from retrieval: bit 0 = topics, bit 1 = episodes, bit 2 = facts. E.g., `"011"` returns episodes and facts. |
| `HYPERMEM_INITIAL_CANDIDATES` | integer | `100` | Candidate pool size before fusion. Pre-retrieval candidate count for both BM25 and dense retrieval. |
| `HYPERMEM_TOPIC_TOP_K` | integer | `10` | Number of top topics to retrieve (k^T in paper). |
| `HYPERMEM_EPISODE_TOP_K` | integer | `10` | Number of top episodes to retrieve within selected topics (k^E). |
| `HYPERMEM_FACT_TOP_K` | integer | `30` | Number of top facts to retrieve within selected episodes (k^F). |
| `temporal_enhancement` | boolean | `true` | Enable temporal context in retrieval. Adds timestamp-based scoring to facts and episodes. |
| `HYPERMEM_USE_RERANKER` | boolean | `true` | Enable reranking stage. If false, skips reranker service calls and passes retrieval scores directly. |
| `RERANKER_BASE_URL` | string | `http://localhost:12810` | Base URL for reranker service (vLLM or compatible). |
| `reranker_config.model_name` | string | `"Qwen3-Reranker-4B"` | Reranker model name. |
| `reranker_max_retries` | integer | `10` | Maximum retries for reranker requests. |

### Adaptive Retrieval Configuration

Adaptive retrieval adjusts top-k values based on query type (factual, temporal, reasoning, commonsense). Enabled when `rerank_type="ada"`.

```python
adaptive_retrieval_config = {
    "factual": {
        "initial_candidates": 180,
        "topic_top_k": 8,
        "episode_top_k": 16,
        "fact_top_k": 24,
    },
    "temporal": {
        "initial_candidates": 200,
        "topic_top_k": 10,
        "episode_top_k": 20,
        "fact_top_k": 30,
    },
    "reasoning": {
        "initial_candidates": 250,
        "topic_top_k": 12,
        "episode_top_k": 25,
        "fact_top_k": 35,
    },
    "commonsense": {
        "initial_candidates": 180,
        "topic_top_k": 8,
        "episode_top_k": 16,
        "fact_top_k": 24,
    },
    "default": {
        "initial_candidates": 200,
        "topic_top_k": 10,
        "episode_top_k": 20,
        "fact_top_k": 30,
    },
}
```

### Stage 4: Response Generation Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `answer_type` | string | `"cot"` | Answer generation style. `"cot"` = chain-of-thought reasoning. |
| `llm_service` | string | `"openai"` | LLM service selector. Routes to config in `llm_config` dict. |
| `llm_config.<service>.*` | dict | See below | LLM backend configuration for each service. |
| `llm_max_retries` | integer | `10` | Maximum retries for LLM requests. |
| `max_concurrent_requests` | integer | `10` | Maximum concurrent LLM requests. Controls parallelism during generation. |

#### Available LLM Services

**OpenAI (OpenRouter)**
```
llm_service: "openai"
Model: gpt-4.1-mini-2025-04-14
Base URL: https://openrouter.ai/api/v1
Temperature: 0 (deterministic)
Max tokens: 16384
```

**Gemini (OpenRouter)**
```
llm_service: "gemini"
Model: google/gemini-2.5-flash
Base URL: https://openrouter.ai/api/v1
Temperature: 0.3
Max tokens: 16384
```

**vLLM (Local)**
```
llm_service: "vllm"
Model: Qwen3-30B
Base URL: http://localhost:8000/v1 (configurable via VLLM_BASE_URL)
Temperature: 0
Max tokens: 20000
```

### Evaluation Configuration (Stage 6)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `judge_llm_config.model` | string | `"gpt-4o-mini"` | LLM used for LLM-as-judge evaluation. |
| `judge_llm_config.base_url` | string | `https://openrouter.ai/api/v1` | Judge LLM endpoint. |
| `judge_llm_config.temperature` | float | `0` | Deterministic evaluation. |

## Environment Variables

All configuration can be overridden via environment variables. Prefix all env vars with `HYPERMEM_` or service-specific prefixes:

### LLM/Service URLs

```bash
export EMBEDDING_BASE_URL=http://localhost:11810/v1
export RERANKER_BASE_URL=http://localhost:12810
export VLLM_BASE_URL=http://localhost:8000/v1
export OPENROUTER_API_KEY=sk-...
```

### Retrieval Parameters

```bash
export HYPERMEM_INITIAL_CANDIDATES=200
export HYPERMEM_TOPIC_TOP_K=15
export HYPERMEM_EPISODE_TOP_K=25
export HYPERMEM_FACT_TOP_K=30
```

### Indexing Parameters

```bash
export HYPERMEM_BM25_INDEXING_MODE=per_level
export HYPERMEM_FUSE_HYPEREDGE_WEIGHTS=true
```

### Experiment Control

```bash
export HYPERMEM_EXPERIMENT_NAME="my_experiment"
export HYPERMEM_USE_RERANKER=false
```

## Output Directory Structure

Each experiment creates a results directory at `results/<experiment_name>/`:

```
results/HyperMem-v3_sum_alpha0.5_RRF_fix-100-10-10-30_r011_wo-rerank_cot/
├── episodes/              # Extracted episode serializations
├── topics/                # Extracted topic serializations
├── facts/                 # Extracted fact serializations
├── hypergraphs/           # Built hypergraph structures
├── bm25_index/            # BM25 search index
├── vectors/               # Embedding vectors for dense retrieval
├── token_stats/           # Token usage per stage
├── search_results.json    # Raw retrieval results
├── retrieval_logs.json    # Detailed retrieval trace
├── responses.json         # Generated answers
└── judged.json            # Evaluation scores
```

## Advanced Configuration

### Disabling Components

```bash
# Run retrieval without reranking (faster, may lose accuracy)
export HYPERMEM_USE_RERANKER=false

# Skip embedding service (use only BM25, if retrieval_type supports it)
export retrieval_type=bm25
```

### Tuning Retrieval Recall

For higher recall (at cost of more LLM calls):

```bash
export HYPERMEM_INITIAL_CANDIDATES=300
export HYPERMEM_TOPIC_TOP_K=20
export HYPERMEM_EPISODE_TOP_K=40
export HYPERMEM_FACT_TOP_K=50
```

### Tuning Retrieval Speed

For faster retrieval (at cost of lower recall):

```bash
export HYPERMEM_INITIAL_CANDIDATES=50
export HYPERMEM_TOPIC_TOP_K=5
export HYPERMEM_EPISODE_TOP_K=5
export HYPERMEM_FACT_TOP_K=15
```

### Local LLM Inference

To use local Qwen3-30B instead of OpenRouter:

```bash
# Start vLLM server on GPU 0-3
bash scripts/serve_vllm.sh

# Configure HyperMem to use local model
export HYPERMEM_LLM_SERVICE=vllm
export VLLM_BASE_URL=http://localhost:8000/v1
python -m hypermem.main.eval
```

## Common Configuration Patterns

### Paper Reproduction (LoCoMo Benchmark)

```bash
export HYPERMEM_EXPERIMENT_NAME="LoCoMo-Paper"
export HYPERMEM_INITIAL_CANDIDATES=100
export HYPERMEM_TOPIC_TOP_K=15
export HYPERMEM_EPISODE_TOP_K=25
export HYPERMEM_FACT_TOP_K=30
export HYPERMEM_USE_RERANKER=true
export OPENROUTER_API_KEY=sk-...
python -m hypermem.main.eval
```

### High-Recall Setting (Multi-Hop Queries)

```bash
export HYPERMEM_EXPERIMENT_NAME="HighRecall"
export HYPERMEM_INITIAL_CANDIDATES=200
export HYPERMEM_TOPIC_TOP_K=20
export HYPERMEM_EPISODE_TOP_K=30
export HYPERMEM_FACT_TOP_K=40
export HYPERMEM_USE_RERANKER=true
python -m hypermem.main.eval
```

### Fast Baseline (BM25 Only)

```bash
export HYPERMEM_EXPERIMENT_NAME="BM25Only"
export retrieval_type=bm25
export HYPERMEM_USE_RERANKER=false
python -m hypermem.main.eval
```

### Ablation: No Reranker

```bash
export HYPERMEM_EXPERIMENT_NAME="NoReranker"
export HYPERMEM_USE_RERANKER=false
python -m hypermem.main.eval --start 4  # Skip re-indexing
```

## Configuration Loading

Configuration is loaded in this order:

1. Python defaults in `ExperimentConfig` class
2. `.env` file at project root (loaded by `python-dotenv`)
3. Environment variables (override `.env`)

To inspect the effective configuration, add a debug script:

```python
from hypermem.config import ExperimentConfig
print(f"Experiment name: {ExperimentConfig.experiment_name}")
print(f"Topic top-k: {ExperimentConfig.retrieval_config['topic_top_k']}")
print(f"Use reranker: {ExperimentConfig.use_reranker}")
```

## Troubleshooting Configuration

**Error: "embedding service returned 500"**
- Check `EMBEDDING_BASE_URL` is correct and service is running
- Run: `curl -X GET http://localhost:11810/v1/models`

**Error: "Missing API key"**
- Set `OPENROUTER_API_KEY`: `export OPENROUTER_API_KEY=sk-...`
- Or set in `.env` file at project root

**High latency during retrieval**
- Reduce `HYPERMEM_INITIAL_CANDIDATES` (default 100)
- Reduce top-k values for topics, episodes, facts
- Disable reranking: `export HYPERMEM_USE_RERANKER=false`

**Out of memory during indexing**
- Reduce embedding batch size (if applicable)
- Process dataset in smaller chunks

## See Also

- [Setup Guide](../../SETUP.md) — Installation and local environment setup
- [Experiment Configuration](./experiments/README.md) — Creating new experiment variants
- `hypermem/config.py` — Full configuration class definition
