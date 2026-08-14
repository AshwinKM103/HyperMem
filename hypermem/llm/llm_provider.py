"""Factory and wrapper for LLM provider implementations.

Provides a unified interface to different LLM backends (OpenAI, etc.)
with support for prompt generation, token tracking, and statistics.
"""

from __future__ import annotations

from typing import Any

from .openai_provider import OpenAIProvider


class LLMProvider:
    """Factory and wrapper for language model providers.

    Supports multiple backend types (e.g., OpenAI) and provides a unified
    interface for text generation with statistics tracking.

    Attributes:
        provider_type: Type of provider (e.g., 'openai').
        provider: The underlying provider instance.
    """

    def __init__(self, provider_type: str, **kwargs: Any) -> None:
        """Initialize LLM provider factory.

        Args:
            provider_type: Type of provider ('openai' is currently supported).
            **kwargs: Arguments passed to the provider constructor.

        Raises:
            ValueError: If provider_type is not supported.
        """
        self.provider_type = provider_type
        if provider_type == "openai":
            self.provider = OpenAIProvider(**kwargs)
        else:
            raise ValueError(f"Unsupported provider type: {provider_type}. Supported types: 'openai'")

    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Generate text completion for a prompt.

        Delegates to the underlying provider implementation, passing through
        all parameters and using the provider's configured max_tokens.

        Args:
            prompt: Input prompt text.
            temperature: Optional sampling temperature (overrides provider default).
            extra_body: Optional additional API parameters.
            response_format: Optional format specification (e.g., JSON mode).

        Returns:
            Generated text completion.
        """
        return await self.provider.generate(
            prompt,
            temperature,
            extra_body,
            response_format,
            max_tokens=self.provider.max_tokens,
        )

    def get_accumulated_stats(self) -> dict[str, Any] | None:
        """Get accumulated usage statistics from the provider.

        Returns token counts, API calls, and other metrics if the provider
        tracks statistics.

        Returns:
            Dictionary of statistics or None if provider does not track stats.
        """
        if hasattr(self.provider, 'get_accumulated_stats'):
            stats: dict[str, Any] | None = self.provider.get_accumulated_stats()
            return stats
        return None

    def reset_accumulated_stats(self) -> None:
        """Reset accumulated usage statistics in the provider.

        Clears all tracked metrics if the provider supports statistics.
        """
        if hasattr(self.provider, 'reset_accumulated_stats'):
            self.provider.reset_accumulated_stats()

