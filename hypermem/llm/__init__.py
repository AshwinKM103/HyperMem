"""
LLM, Embedding, and Reranking Provider Implementations.

Provides abstraction layers for multiple external services:
- Language model generation (text completion, extraction, evaluation)
- Dense embedding computation (semantic vector representation)
- Semantic reranking (relevance scoring for retrieval results)

Backends:
    - LLM: OpenAI API via OpenRouter (gpt-4, Qwen3, etc.)
    - Embeddings: Qwen3-based embedding service (local/remote)
    - Reranker: Qwen3-based semantic reranking (BM25 score fusion)

Key modules:
    - protocol.py: Structural typing contracts (Protocol definitions)
    - llm_provider.py: Factory for LLM backend selection
    - openai_provider.py: OpenAI-compatible API implementation
    - embedding_provider.py: Dense vector embedding generation
    - reranker_provider.py: Semantic relevance reranking

Example:
    >>> from hypermem.llm import llm_provider
    >>> llm = llm_provider.get_provider("openai", base_url=..., api_key_env=...)
    >>> response = await llm.generate("Summarize: ...")
"""
