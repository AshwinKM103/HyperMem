# HyperMem Experiment Configuration

This directory is designed to hold experiment configuration variants and ablation studies for HyperMem. Currently, HyperMem uses environment variable-based configuration, but this documents the pattern for creating experiment presets.

## Quick Start: Running Experiments

### Paper Baseline

```bash
# Run the LoCoMo benchmark configuration (paper results)
export HYPERMEM_EXPERIMENT_NAME="LoCoMo-Paper"
export HYPERMEM_INITIAL_CANDIDATES=100
export HYPERMEM_TOPIC_TOP_K=15
export HYPERMEM_EPISODE_TOP_K=25
export HYPERMEM_FACT_TOP_K=30
export HYPERMEM_USE_RERANKER=true
python -m hypermem.main.eval
```

### Run Specific Pipeline Stages

```bash
# Extract and build hypergraph only (skip retrieval and generation)
python -m hypermem.main.eval --stages 1 2 3

# Run only retrieval and evaluation (assuming extraction/indexing complete)
python -m hypermem.main.eval --stages 4 5 6

# Run stage 4 (response generation) with existing index
python -m hypermem.main.eval --start 4
```

## Creating Experiment Variants

### Pattern 1: Ablation Study (Component Removal)

**Objective**: Measure contribution of a specific component.

**Example: Disable Reranking**

```bash
# Save current results
export HYPERMEM_EXPERIMENT_NAME="FullPipeline"
python -m hypermem.main.eval

# Ablate reranking
export HYPERMEM_EXPERIMENT_NAME="NoReranker"
export HYPERMEM_USE_RERANKER=false
python -m hypermem.main.eval --start 4  # Skip indexing; reuse existing index
```

**Comparison**: Compare `FullPipeline` vs `NoReranker` evaluation scores.

### Pattern 2: Retrieval Tuning (Hyperparameter Search)

**Objective**: Find optimal top-k values for your use case.

**Example: High-Precision Setting**

```bash
export HYPERMEM_EXPERIMENT_NAME="HighPrecision"
export HYPERMEM_INITIAL_CANDIDATES=50
export HYPERMEM_TOPIC_TOP_K=5
export HYPERMEM_EPISODE_TOP_K=10
export HYPERMEM_FACT_TOP_K=15
export HYPERMEM_USE_RERANKER=true
python -m hypermem.main.eval --start 4
```

**Example: High-Recall Setting**

```bash
export HYPERMEM_EXPERIMENT_NAME="HighRecall"
export HYPERMEM_INITIAL_CANDIDATES=300
export HYPERMEM_TOPIC_TOP_K=25
export HYPERMEM_EPISODE_TOP_K=50
export HYPERMEM_FACT_TOP_K=60
export HYPERMEM_USE_RERANKER=true
python -m hypermem.main.eval --start 4
```

### Pattern 3: Architecture Variant (Algorithm Change)

**Objective**: Test alternative implementations or approaches.

**Example: BM25-Only Retrieval**

```bash
export HYPERMEM_EXPERIMENT_NAME="BM25Only"
# Note: requires setting retrieval_type in config.py or via monkey-patch
# (This requires code modification; see next section)
python -m hypermem.main.eval
```

## Extending the Configuration System

### Option A: Environment Variable Presets (Recommended for Phase 1)

Create shell scripts in this directory for common presets:

```bash
# experiments/baseline.sh
#!/bin/bash
export HYPERMEM_EXPERIMENT_NAME="Baseline"
export HYPERMEM_INITIAL_CANDIDATES=100
export HYPERMEM_TOPIC_TOP_K=10
export HYPERMEM_EPISODE_TOP_K=10
export HYPERMEM_FACT_TOP_K=30
export HYPERMEM_USE_RERANKER=true
python -m hypermem.main.eval "$@"
```

Usage:

```bash
bash experiments/baseline.sh --start 4  # Run retrieval stage only
```

### Option B: Hydra Configuration (Future Enhancement)

The project has Hydra/OmegaConf in requirements but doesn't use it yet. To adopt Hydra config:

1. Create YAML files in `config/defaults/` and `config/experiments/`:
   ```
   config/
   ├── defaults/
   │   ├── model.yaml          # LLM settings
   │   ├── retrieval.yaml      # Retrieval parameters
   │   ├── indexing.yaml       # Stage 2 settings
   │   └── config.yaml         # Root config
   └── experiments/
       ├── baseline.yaml
       ├── high_recall.yaml
       └── ablation_no_reranker.yaml
   ```

2. Modify `hypermem/config.py` to use Hydra:
   ```python
   from hydra import compose, initialize_config_dir
   from omegaconf import OmegaConf
   
   config_dir = Path(__file__).parent / "configs"
   with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
       cfg = compose(config_name="config")
   ```

3. Run with experiment override:
   ```bash
   python -m hypermem.main.eval -cn config experiment=high_recall
   ```

This is a larger refactor (Phase 2+) and not required for Phase 1 documentation.

## Ablation Study Examples

### Ablation: Embedding Aggregation

Test different hyperedge embedding aggregation functions:

```bash
# Sum aggregation (default)
export HYPERMEM_EXPERIMENT_NAME="AggSum"
# (already default in config.py)
python -m hypermem.main.eval --stages 1 2 3

# For other aggregation types, modify config.py temporarily or extend it
```

### Ablation: Node Embedding Update Weight

Test different λ (lambda) values for node update propagation:

```bash
# lambda = 0.5 (paper default)
export HYPERMEM_EXPERIMENT_NAME="Lambda05"
python -m hypermem.main.eval

# lambda = 0.3 (lower influence from hyperedges)
# Requires config.py modification:
# node_emb_update_weight: float = 0.3
export HYPERMEM_EXPERIMENT_NAME="Lambda03"
# ... then run pipeline

# lambda = 0.7 (higher influence from hyperedges)
# Requires config.py modification:
# node_emb_update_weight: float = 0.7
export HYPERMEM_EXPERIMENT_NAME="Lambda07"
# ... then run pipeline
```

### Ablation: BM25 Indexing Mode

Test corpus pooling strategy:

```bash
# Pooled indexing (default): single BM25 index over all nodes
export HYPERMEM_BM25_INDEXING_MODE=pooled
export HYPERMEM_EXPERIMENT_NAME="BM25Pooled"
python -m hypermem.main.eval --stages 1 2 3

# Per-level indexing: separate indices per node type
export HYPERMEM_BM25_INDEXING_MODE=per_level
export HYPERMEM_EXPERIMENT_NAME="BM25PerLevel"
python -m hypermem.main.eval --stages 1 2 3
```

### Ablation: Hyperedge Weight Fusion

Test whether hyperedge weights improve retrieval:

```bash
# Without weight fusion (default)
export HYPERMEM_FUSE_HYPEREDGE_WEIGHTS=false
export HYPERMEM_EXPERIMENT_NAME="NoWeightFusion"
python -m hypermem.main.eval

# With weight fusion
export HYPERMEM_FUSE_HYPEREDGE_WEIGHTS=true
export HYPERMEM_EXPERIMENT_NAME="WithWeightFusion"
python -m hypermem.main.eval
```

## Benchmark Configurations

### LoCoMo Benchmark (Paper)

Reproduces results from the ACL 2026 paper:

```bash
export HYPERMEM_EXPERIMENT_NAME="LoCoMo-Paper"
export HYPERMEM_INITIAL_CANDIDATES=100
export HYPERMEM_TOPIC_TOP_K=15
export HYPERMEM_EPISODE_TOP_K=25
export HYPERMEM_FACT_TOP_K=30
export HYPERMEM_USE_RERANKER=true
export HYPERMEM_BM25_INDEXING_MODE=pooled
export HYPERMEM_FUSE_HYPEREDGE_WEIGHTS=false
python -m hypermem.main.eval
```

Expected result: ~92.73% LLM-as-judge accuracy on LoCoMo-10.

## Configuration Interpretation: Which Settings Affect Which Stages?

| Setting | Stage 2 | Stage 3 | Stage 4 | Stage 5 | Stage 6 |
|---------|---------|---------|---------|---------|---------|
| `hyperedge_emb_aggregate_type` | X | - | - | - | - |
| `node_emb_update_weight` | X | - | - | - | - |
| `HYPERMEM_BM25_INDEXING_MODE` | X | - | - | - | - |
| `HYPERMEM_FUSE_HYPEREDGE_WEIGHTS` | - | X | - | - | - |
| `EMBEDDING_BASE_URL` | X | X | - | - | - |
| `HYPERMEM_INITIAL_CANDIDATES` | - | X | - | - | - |
| `HYPERMEM_TOPIC_TOP_K` | - | X | - | - | - |
| `HYPERMEM_EPISODE_TOP_K` | - | X | - | - | - |
| `HYPERMEM_FACT_TOP_K` | - | X | - | - | - |
| `HYPERMEM_USE_RERANKER` | - | X | - | - | - |
| `RERANKER_BASE_URL` | - | X | - | - | - |
| `llm_service` | - | - | X | - | - |
| `OPENROUTER_API_KEY` | - | - | X | - | - |
| `max_concurrent_requests` | - | - | X | - | - |
| `judge_llm_config` | - | - | - | - | X |

**Key**: X = setting affects this stage; - = no effect.

## Experiment Result Structure

After running an experiment, results are in `results/<experiment_name>/`:

```
results/LoCoMo-Paper_sum_alpha0.5_RRF_fix-100-15-25-30_r011_wo-rerank_cot/
├── episodes.pkl                    # Extracted episodes
├── topics.pkl                      # Extracted topics
├── facts.pkl                       # Extracted facts
├── hypergraph.pkl                  # Hypergraph structure
├── bm25_index/                     # BM25 index files
├── vectors/                        # Embedding vectors
├── token_stats.json                # Token usage per stage
├── search_results.json             # Raw retrieval ranking scores
├── retrieval_logs.json             # Detailed per-query retrieval trace
├── responses.json                  # Generated answers
└── judged.json                     # Evaluation results
```

### Comparing Experiments

Use `judged.json` to compare evaluation metrics:

```bash
# Compare two experiments
python3 << 'EOF'
import json
from pathlib import Path

exp1 = json.load(open("results/LoCoMo-Paper/judged.json"))
exp2 = json.load(open("results/NoReranker/judged.json"))

print("LoCoMo-Paper accuracy:", sum(exp1['scores']) / len(exp1['scores']))
print("NoReranker accuracy:", sum(exp2['scores']) / len(exp2['scores']))
EOF
```

## Best Practices

1. **Isolate Variables**: Change only one hyperparameter per experiment to measure its effect.
2. **Use Meaningful Names**: Experiment names should reflect the configuration. E.g., `"HighRecall_k20-40-50"` is better than `"exp_v2"`.
3. **Document Results**: After running experiments, keep a log:
   ```
   # Experiment Log
   - LoCoMo-Paper: 92.73% accuracy (baseline, paper reproduction)
   - NoReranker: 91.2% accuracy (-1.53% from reranker)
   - HighRecall: 93.1% accuracy (+0.37% from higher top-k, +2x retrieval cost)
   ```
4. **Reuse Indices**: Use `--start 4` or `--start 5` to skip expensive extraction/indexing stages when only changing retrieval parameters.
5. **Version Datasets**: Keep dataset version in experiment name. E.g., `"LoCoMo-Paper-v1"`, `"LoCoMo-Paper-v2"`.

## See Also

- [Configuration Reference](../README.md) — Full configuration parameter documentation
- [Setup Guide](../../SETUP.md) — Installation and local environment
- `hypermem/config.py` — Configuration class implementation
- `hypermem/main/eval.py` — Pipeline runner with stage selection options
