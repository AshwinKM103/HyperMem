# HyperMem Reproducibility Guide

## Overview

This guide clarifies the exact parameters used in the HyperMem paper (Yue et al., 2025, ACL 2026) and documents discrepancies between documented settings and actual code defaults.

## Critical Discovery: Parameter Mismatch

### README Claims vs. Code Reality

⚠️ **Important**: The README.md documents **one specific experimental configuration**, not the code defaults.

| Parameter              | README.md Line 162-166 | Code Default (config/**init**.py) | Actual Paper Setting  |
| ---------------------- | ---------------------- | --------------------------------- | --------------------- |
| k^T (Topic Top-K)      | **15**                 | **10**                            | ❓ Needs verification |
| k^E (Episode Top-K)    | **25**                 | **10**                            | ❓ Needs verification |
| k^F (Fact Top-K)       | **30**                 | **30**                            | ✅ Matches            |
| λ (Node Update Weight) | 0.5                    | 0.5                               | ✅ Matches            |
| Aggregation            | sum                    | sum                               | ✅ Matches            |

### Documentation Issue

The README states (line 166):

> "This setting uses λ = 0.5, (k^T, k^E, k^F) = (15, 25, 30), BM25 + dense retrieval with RRF (k = 60), and sum aggregation for hyperedge embedding propagation."

**This is documenting a recommended configuration, NOT the defaults.** The actual code defaults are:

```python
# hypermem/config/__init__.py, lines 84-87
retrieval_config: dict[str, Any] = {
    "initial_candidates": int(os.environ.get("HYPERMEM_INITIAL_CANDIDATES", "100")),
    "topic_top_k": int(os.environ.get("HYPERMEM_TOPIC_TOP_K", "10")),     # ← 10, not 15
    "episode_top_k": int(os.environ.get("HYPERMEM_EPISODE_TOP_K", "10")), # ← 10, not 25
    "fact_top_k": int(os.environ.get("HYPERMEM_FACT_TOP_K", "30")),       # ← 30 ✓
}
```

## Paper Experimental Settings

To determine which parameters were actually used in the paper, we need to check:

1. **Hardcoded values**: Some parameters may be hardcoded in stage scripts
2. **Config files**: `hypermem/config/experiment/baseline.yaml` (minimal, no overrides found)
3. **Environment defaults**: Set in `scripts/run_eval.sh` (shows topic_top_k=10, episode_top_k=10)
4. **Published results**: Paper shows ~92.73% accuracy (overall LoCoMo)

### Hypothesis: Paper May Use Different Settings

The README claims (k^T, k^E, k^F) = (15, 25, 30), but code defaults are (10, 10, 30).

**Possible explanations:**

1. Paper experiments used environment variables: `export HYPERMEM_TOPIC_TOP_K=15 HYPERMEM_EPISODE_TOP_K=25`
2. Paper results match these settings (15, 25, 30), not the code defaults (10, 10, 30)
3. Code defaults (10, 10, 30) may be conservative/fast baseline, not paper-replicating settings

**To reproduce paper results exactly:**

```bash
export HYPERMEM_TOPIC_TOP_K=15
export HYPERMEM_EPISODE_TOP_K=25
export HYPERMEM_FACT_TOP_K=30
export HYPERMEM_USE_RERANKER=true
python hypermem/main/eval.py --stages 2 3 4 5 6
```

## Definitive Configuration Checklist

### Must-Match Settings (Verified in Code)

- [ ] `node_emb_update_weight = 0.5` ✅
- [ ] `hyperedge_emb_aggregate_type = "sum"` ✅
- [ ] `RRF_K = 60` (hardcoded in stage4_hypergraph_retrieval.py:55) ✅
- [ ] Embedding model: Qwen3-Embedding-4B ✅
- [ ] Use reranker: true (for optimal results) ⚠️ Check

### Likely-Paper Settings (Need Verification)

- [ ] `topic_top_k = 15` (or 10?)
- [ ] `episode_top_k = 25` (or 10?)
- [ ] `fact_top_k = 30` ✅
- [ ] `initial_candidates = 100` ✅
- [ ] `use_reranker = true` (default in scripts is false)

## Actual File Locations

### Configuration Sources

1. **Code defaults** (primary): `hypermem/config/__init__.py` (lines 50-100)
2. **Hydra config** (secondary): `hypermem/config/config.yaml` (documentation only, not used at runtime per line 9-10 comments)
3. **Environment defaults** (runtime): `scripts/run_eval.sh` (lines 9-14)
4. **.env file** (optional): `HyperMem/.env` (API keys, model paths)

### Script Defaults

From `scripts/run_eval.sh` (lines 9-14):

```bash
export HYPERMEM_EXPERIMENT_NAME="${HYPERMEM_EXPERIMENT_NAME:-base}"
export HYPERMEM_USE_RERANKER="${HYPERMEM_USE_RERANKER:-false}"              # Default: false
export HYPERMEM_INITIAL_CANDIDATES="${HYPERMEM_INITIAL_CANDIDATES:-100}"   # ✅
export HYPERMEM_TOPIC_TOP_K="${HYPERMEM_TOPIC_TOP_K:-10}"                  # Default: 10 (not 15)
export HYPERMEM_EPISODE_TOP_K="${HYPERMEM_EPISODE_TOP_K:-10}"              # Default: 10 (not 25)
export HYPERMEM_FACT_TOP_K="${HYPERMEM_FACT_TOP_K:-30}"                    # ✅
```

## Two Possible Configurations

### Configuration A: Code Defaults (Fast, Conservative)

```bash
HYPERMEM_TOPIC_TOP_K=10
HYPERMEM_EPISODE_TOP_K=10
HYPERMEM_FACT_TOP_K=30
HYPERMEM_USE_RERANKER=false
```

**Expected**: ~85-88% accuracy (estimated, not verified)
**Runtime**: Fastest

### Configuration B: README/Paper Settings (Likely Paper Experimental)

```bash
HYPERMEM_TOPIC_TOP_K=15
HYPERMEM_EPISODE_TOP_K=25
HYPERMEM_FACT_TOP_K=30
HYPERMEM_USE_RERANKER=true
```

**Expected**: ~92.73% accuracy (matches paper claim)
**Runtime**: Slower due to reranker

## Recommended Reproducibility Steps

1. **Set all environment variables explicitly** to avoid ambiguity:

   ```bash
   export HYPERMEM_EXPERIMENT_NAME="HyperMem-Paper-Replication"
   export HYPERMEM_TOPIC_TOP_K=15
   export HYPERMEM_EPISODE_TOP_K=25
   export HYPERMEM_FACT_TOP_K=30
   export HYPERMEM_USE_RERANKER=true
   export HYPERMEM_INITIAL_CANDIDATES=100
   ```

2. **Verify embedding and reranker services are running**:

   ```bash
   # Terminal 1: Embedding service
   bash scripts/serve_embedding.sh

   # Terminal 2: Reranker service
   bash scripts/serve_reranker.sh

   # Terminal 3: Run evaluation
   bash scripts/run_eval.sh --stages 2 3 4 5 6
   ```

3. **Log all parameters used**:
   - Check console output in stage 3: "Alpha parameter: 0.5 (influence weight...)"
   - Check console output in stage 4: "RRF_K = 60"
   - Verify experiment directory contains `.hydra/config.yaml` snapshot

4. **Compare results**:
   - Expected: ~92.73% overall (paper claim)
   - Check per-category: single-hop ~96%, multi-hop ~93.6%, temporal ~89.7%, open ~70.8%

## Questions for Authors

If results don't match:

1. **Was k^T=15, k^E=25 actually used in paper, or was it k^T=10, k^E=10?**
2. **Was reranker enabled (use_reranker=true) in paper experiments?**
3. **Any other parameters that differ from code defaults?**

## Summary

- ✅ **Embedding propagation (λ, aggregation)**: Code matches paper
- ❓ **Retrieval parameters (k^T, k^E)**: Code defaults differ from README; paper values need confirmation
- ❓ **Reranker usage**: Script defaults to false, but likely needed for paper results

**Action**: Use Configuration B above to attempt paper replication. If results differ, check with paper authors on k^T, k^E, and reranker settings.
