# HyperMem Configuration Defaults and Reproducibility Guide

This document specifies the exact configuration defaults used in the HyperMem paper (Yue et al., 2025) experiments and how to ensure reproducibility.

## Critical Parameters for Paper Reproducibility

### Hyperedge Embedding Propagation

| Parameter                      | Paper Value | Config Location                  | Notes                                                                                                                         |
| ------------------------------ | ----------- | -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| **λ (node_emb_update_weight)** | 0.5         | `hypermem/config/__init__.py:56` | Controls influence of hyperedge embeddings on node embeddings: `h'_v = h_v + λ · Agg(h_e)`                                    |
| **Aggregation Function**       | sum         | `hypermem/config/__init__.py:55` | Method for combining incident hyperedges: `"sum"` (highlights hub nodes) or `"mean"` (stable). Paper experiments use `"sum"`. |

**Verification**: To ensure default values are used, check `hypermem/config/__init__.py`:

```python
# Line 55-56
hyperedge_emb_aggregate_type: str = "sum"
node_emb_update_weight: float = 0.5
```

### Retrieval Parameters

| Parameter                | Paper Value | Config Location                                   | Notes                                                         |
| ------------------------ | ----------- | ------------------------------------------------- | ------------------------------------------------------------- |
| **RRF k constant**       | 60          | `hypermem/main/stage4_hypergraph_retrieval.py:55` | Reciprocal Rank Fusion constant: `RRF(d) = Σ 1/(k + rank(d))` |
| **Top-k Topics (k^T)**   | 15          | README.md, line 162                               | Number of topics to retrieve in Stage 1                       |
| **Top-k Episodes (k^E)** | 25          | README.md, line 162                               | Number of episodes to retrieve in Stage 2                     |
| **Top-k Facts (k^F)**    | 30          | README.md, line 162                               | Number of facts to retrieve in Stage 3                        |
| **Initial Candidates**   | 100         | README.md, line 161                               | Pre-fusion candidate pool before RRF                          |
| **Use Reranker**         | true        | README.md, line 159                               | Whether to apply Qwen3-Reranker-48B for final ranking         |

**Verification**: To use paper defaults, set environment variables:

```bash
export HYPERMEM_EXPERIMENT_NAME="HyperMem-v3"
export HYPERMEM_USE_RERANKER=true
export HYPERMEM_INITIAL_CANDIDATES=100
export HYPERMEM_TOPIC_TOP_K=15
export HYPERMEM_EPISODE_TOP_K=25
export HYPERMEM_FACT_TOP_K=30
```

Or use the baseline configuration: `hypermem/config/experiment/baseline.yaml`

## Implementation Notes

### Aggregation Function Clarification

The paper does not explicitly specify whether sum or mean aggregation is used in the hyperedge embedding propagation step. **The code defaults to `"sum"`**, which means:

- Nodes connected to more hyperedges receive larger adjustments (emphasizes hub nodes)
- This is the correct setting for reproducibility

If you want to experiment with mean aggregation for stability:

```python
config.hyperedge_emb_aggregate_type = "mean"
```

### Alpha Parameter (λ) - Function Signature vs Config Default

⚠️ **Important**: There's a discrepancy in default values:

- Function signature default (stage3_hypergraph_index.py:850): `alpha: float = 1.0`
- Config default (config/**init**.py:56): `node_emb_update_weight: float = 0.5`

**The correct paper value is 0.5**. The runtime code (line 1047) correctly uses:

```python
alpha = getattr(config, "node_emb_update_weight", 1.0)
```

To avoid confusion, always use the config-driven default (0.5) rather than passing alpha directly to functions.

## Step-by-Step Reproducibility Checklist

### Stage 1: Episode Detection

- ✅ Uses LLM-driven boundary detection (hardcoded in prompts)
- ✅ Outputs: Episode nodes with summary, timestamp, participants

### Stage 2: Hypergraph Extraction

- ✅ Topic aggregation via streaming topic matching
- ✅ Fact extraction with confidence scores
- ✅ Hyperedge creation with weights

### Stage 3: Embedding Index Building

- ✅ Node embedding generation: Qwen3-Embedding-4B
- ✅ Hyperedge embedding: softmax-normalized weighted sum
- ✅ Node embedding update: `h'_v = h_v + 0.5 * Agg(h_e)` where Agg = sum
- **Critical setting**: `node_emb_update_weight=0.5`, `hyperedge_emb_aggregate_type="sum"`

### Stage 4: Hierarchical Retrieval

- ✅ Dual index (BM25 + dense embeddings)
- ✅ RRF fusion with k=60
- ✅ Optional reranking (default: enabled)
- **Critical settings**: `k^T=15, k^E=25, k^F=30`

### Stage 5: Response Generation

- ✅ Context construction from retrieved facts
- ✅ LLM answer generation

### Stage 6: Evaluation

- ✅ LLM-as-judge (GPT-4o-mini) scoring
- ✅ 3 evaluation rounds, averaged

## Expected Performance

With default settings, you should see:

- **Overall LoCoMo accuracy**: ~92.73% (LLM-as-judge)
- **Single-hop**: ~96.08%
- **Multi-hop**: ~93.62%
- **Temporal**: ~89.72%
- **Open Domain**: ~70.83%

If your results differ significantly:

1. ✅ Verify `node_emb_update_weight=0.5` in config
2. ✅ Verify `hyperedge_emb_aggregate_type="sum"` in config
3. ✅ Check `node_emb_update_weight` is NOT overridden in command-line args
4. ✅ Verify embeddings use Qwen3-Embedding-4B (not a different model)
5. ✅ Verify RRF k constant is 60

## Files to Reference

- **Config defaults**: `hypermem/config/__init__.py` (lines 55-56)
- **Retrieval parameters**: `hypermem/main/stage4_hypergraph_retrieval.py` (line 55)
- **Embedding propagation**: `hypermem/main/stage3_hypergraph_index.py` (lines 650-756)
- **Retrieval logic**: `hypermem/main/stage4_hypergraph_retrieval.py` (lines 592-1019)

## Questions?

If reproducibility issues arise:

1. Check all config parameters match this guide
2. Verify environment variables are set correctly
3. Inspect the experiment output in `results/<experiment_name>/` for intermediate artifacts
4. Review `hypermem/config/config.yaml` for any local overrides
