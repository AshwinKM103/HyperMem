"""
Structural Typing Protocols for LLM, Embedding, and Reranking Backends.

Defines typing contracts (Protocol classes) that concrete provider implementations
must satisfy. Enables duck-typing and polymorphic provider selection without
requiring explicit inheritance. Also defines exception types for error handling.

Protocols defined:
    - LLMProvider: Text generation interface (prompt → completion)
    - EmbeddingProvider: Dense vector generation interface (text → embedding)
    - RerankerProvider: Relevance scoring interface (query + doc → score)
    - LLMError: Exception type for provider failures

Each protocol specifies method signatures and behavior contracts. Concrete
implementations (OpenAIProvider, etc.) conform by implementing these methods
without inheriting from the Protocol itself.

Example:
    >>> async def call_llm(provider: LLMProvider, prompt: str) -> str:
    ...     return await provider.generate(prompt)
    >>> # Works with any provider that implements LLMProvider protocol
    >>> result = await call_llm(OpenAIProvider(...), "Summary: ...")
"""

from __future__ import annotations

from typing import Any, Protocol


class LLMProvider(Protocol):
    """Interface every LLM provider used for text generation must satisfy.

    Structural, not nominal: a class conforms by defining `generate`, `test_connection` and
    `__repr__` with compatible signatures, without inheriting from this Protocol. Any extra
    parameters an implementation adds must be keyword-only so its `generate` stays
    substitutable for this one.
    """

    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """
        Generate a response for the given prompt.

        Args:
            prompt: Input prompt text
            temperature: Optional temperature override for this request; falls back to the
                provider's configured default when None
            extra_body: Optional provider-specific request body fields, merged into the
                outgoing payload. Implementations may ignore fields they do not recognise
            response_format: Optional output format constraint, e.g. a JSON schema or
                `{"type": "json_object"}`, passed through to the backend API

        Returns:
            Generated response text

        Raises:
            LLMError: If generation fails
        """
        ...

    async def test_connection(self) -> bool:
        """
        Test the connection to the LLM provider.

        Returns:
            True if connection successful, False otherwise
        """
        ...

    def __repr__(self) -> str:
        """String representation of the provider."""
        ...


class LLMError(Exception):
    """Exception raised for LLM-related errors."""
    pass
