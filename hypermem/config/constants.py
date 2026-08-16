"""
Centralized configuration constants for the HyperMem pipeline.

Consolidates magic numbers, thresholds, and configuration values that control
extraction, indexing, and retrieval behavior. Each constant documents its source
and purpose within the pipeline.

This module holds only configuration values, not logic. Import constants by name
rather than using inline literals to maintain consistency across pipeline stages
and facilitate future tuning.

Key constants:
    - Extraction: Confidence thresholds and batch sizes for fact/topic/episode extraction
    - Indexing: BM25 and vector embedding batch sizes
    - Retrieval: Top-K values, weighting schemes, and fusion parameters
    - Evaluation: Metrics computation settings

Example:
    >>> from hypermem.config.constants import EMBEDDING_BATCH_SIZE
    >>> embeddings = batch_process(items, batch_size=EMBEDDING_BATCH_SIZE)
"""

from __future__ import annotations

# ==================== Extraction: Confidence & Matching ====================

# Default confidence assigned to LLM-extracted facts/topics when the model
# does not report one explicitly.
# Source: extractors default confidence conventions.
DEFAULT_EXTRACTION_CONFIDENCE = 0.8

# Confidence threshold above which an extraction is treated as high-confidence
# (e.g. for filtering low-quality topic/fact matches before indexing).
HIGH_EXTRACTION_CONFIDENCE = 0.9

# Minimum similarity score for a topic match to be accepted as the same topic
# rather than spawning a new one.
# Source: extractors/topic_extractor.py:296 (topic_match_confidence_threshold).
TOPIC_MATCH_CONFIDENCE_THRESHOLD = 0.6

# ==================== Extraction: Batch Sizes ====================

# Max topics included per LLM topic-matching call.
# Source: extractors/topic_extractor.py:295, main/stage2_hypergraph_extraction.py:446.
TOPIC_MATCH_BATCH_SIZE = 10

# Embedding requests batched per call when building the vector index.
# Source: main/stage3_hypergraph_index.py:487.
EMBEDDING_BATCH_SIZE = 256

# ==================== Retrieval ====================

# Node embedding update weight when fusing new evidence into an existing
# hyperedge/node embedding (exponential-moving-average style blend).
# Source: config/__init__.py::ExperimentConfig.node_emb_update_weight.
NODE_EMBEDDING_UPDATE_WEIGHT = 0.5

# Default number of initial candidates pulled before reranking.
# Source: config/__init__.py::ExperimentConfig.retrieval_config (env: HYPERMEM_INITIAL_CANDIDATES).
DEFAULT_INITIAL_CANDIDATES = 100

# Default top-k values per node type at retrieval time.
# Source: config/__init__.py::ExperimentConfig.retrieval_config.
# Note: Updated to paper values (k^T=15, k^E=25) matching the recommended
# configuration in README.md for paper replication. See PAPER_FIDELITY_ACTION_ITEMS.md.
DEFAULT_TOPIC_TOP_K = 15
DEFAULT_EPISODE_TOP_K = 25
DEFAULT_FACT_TOP_K = 30

# ==================== Display / Truncation ====================

# Max characters of extracted text shown in progress/debug output before
# truncation, to keep console/log output readable.
# Source: extractors/fact_extractor.py:434,651.
MAX_DISPLAY_LENGTH_FACT = 1500

# Source: extractors/topic_extractor.py:422,556,805.
MAX_DISPLAY_LENGTH_TOPIC = 1000

# ==================== LLM: Retries & Tokens ====================

# Max retry attempts for external service calls (embedding, reranker, LLM).
# Source: config/__init__.py::ExperimentConfig (embedding_max_retries,
# reranker_max_retries, llm_max_retries all default to 10).
DEFAULT_SERVICE_MAX_RETRIES = 10

# Lower retry budget used for lighter-weight extraction calls.
# Source: extractors/conv_episode_extractor.py:530.
CONV_EPISODE_EXTRACTION_MAX_RETRIES = 3

# Retry budget for the LoCoMo grading/judge LLM call.
# Source: main/stage6_eval.py:71 (locomo_grader default).
GRADER_MAX_RETRIES = 5

# Max tokens for response generation calls.
# Source: main/stage5_response.py:75.
RESPONSE_MAX_TOKENS = 4096

# Max tokens for the primary generation LLM configs (openai/gemini).
# Source: config/__init__.py::ExperimentConfig.llm_config.
LLM_MAX_TOKENS_DEFAULT = 16384

# Max tokens for the local vLLM-served model config, which tends to have a
# larger context budget available.
# Source: config/__init__.py::ExperimentConfig.llm_config["vllm"].
LLM_MAX_TOKENS_VLLM = 20000

# ==================== Concurrency ====================

# Default max concurrent in-flight requests to external services
# (embedding/reranker/LLM) under a semaphore.
# Source: config/__init__.py::ExperimentConfig.max_concurrent_requests.
DEFAULT_MAX_CONCURRENT_REQUESTS = 10

# ==================== Dataset ====================

# Default number of conversations processed when no explicit count is given.
# Source: config/__init__.py::ExperimentConfig.num_conv.
DEFAULT_NUM_CONVERSATIONS = 10
