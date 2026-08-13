from __future__ import annotations

from typing import Any

from .openai_provider import OpenAIProvider


class LLMProvider:
    def __init__(self, provider_type: str, **kwargs: Any) -> None:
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
        return await self.provider.generate(
            prompt,
            temperature,
            extra_body,
            response_format,
            max_tokens=self.provider.max_tokens,
        )

    def get_accumulated_stats(self) -> dict[str, Any] | None:
        """Get accumulated statistics"""
        if hasattr(self.provider, 'get_accumulated_stats'):
            stats: dict[str, Any] | None = self.provider.get_accumulated_stats()
            return stats
        return None
    
    def reset_accumulated_stats(self) -> None:
        """Reset accumulated statistics"""
        if hasattr(self.provider, 'reset_accumulated_stats'):
            self.provider.reset_accumulated_stats()

