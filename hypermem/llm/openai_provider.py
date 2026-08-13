"""
OpenAI LLM provider implementation using OpenRouter.

This provider uses OpenRouter API to access OpenAI models.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from typing import Any, Dict, Optional

import aiohttp

from hypermem.utils.logger import get_logger

from .protocol import LLMError, LLMProvider

logger = get_logger(__name__)

class OpenAIProvider(LLMProvider):
    """
    OpenAI LLM provider using OpenRouter API.

    This provider uses OpenRouter to access OpenAI models with environment variable configuration.
    """

    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: Optional[int] = 100 * 1024,
        enable_stats: bool = False,  # Optional statistics feature, disabled by default
        **kwargs: Any,
    ) -> None:
        """
        Initialize OpenAI provider.

        Args:
            model: Model name (e.g., "gpt-4o-mini", "gpt-4o")
            api_key: OpenRouter API key (defaults to OPENROUTER_API_KEY env var)
            base_url: OpenRouter base URL (defaults to OpenRouter endpoint)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            enable_stats: Enable usage statistics accumulation (default: False)
            **kwargs: Additional arguments (ignored for now)
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_stats = enable_stats

        # Use OpenRouter API key and base URL
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.base_url = base_url or "https://openrouter.ai/api/v1"
        
        # Optional statistics feature (disabled by default, does not affect existing usage)
        self.current_call_stats: Optional[Dict[str, Any]] = None
        self.accumulated_stats: Dict[str, Any] = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
            'call_count': 0,
            'total_duration': 0.0
        }

    async def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        *,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate a response for the given prompt.

        Args:
            prompt: Input prompt
            temperature: Override temperature for this request
            extra_body: Additional provider-specific request body fields (unused by this
                provider today; accepted to satisfy the LLMProvider protocol).
            response_format: Optional response format constraint (e.g. JSON schema).
            max_tokens: Override max tokens for this request. Keyword-only so this
                provider's signature stays substitutable for LLMProvider.generate.

        Returns:
            Generated response text

        Raises:
            LLMError: If generation fails
        """
        # Use time.perf_counter() for more precise time measurement
        start_time = time.perf_counter()
        # Prepare request data
        provider_env = os.getenv("LLM_OPENROUTER_PROVIDER", "default")
        openrouter_provider: Optional[Dict[str, Any]]
        if provider_env != "default":
            provider_list = [p.strip() for p in provider_env.split(',')]
            openrouter_provider = {
                "order": provider_list,
                "allow_fallbacks": False
            }
        else:
            openrouter_provider = None
        # Prepare request data
        data: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature if temperature is not None else self.temperature,
            "provider": openrouter_provider,
            "response_format": response_format
        }
        # print(data)
        # print(data["extra_body"])
        # Add max_tokens if specified
        if max_tokens is not None:
            data["max_tokens"] = max_tokens
        elif self.max_tokens is not None:
            data["max_tokens"] = self.max_tokens
        
        # Use async aiohttp instead of synchronous urllib
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.api_key}'
        }
        max_retries = 3
        for retry_num in range(max_retries):
            try:
                timeout = aiohttp.ClientTimeout(total=600)
                async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                    async with session.post(
                        f"{self.base_url}/chat/completions",
                        json=data,
                        headers=headers
                    ) as response:
                        chunks = []
                        async for chunk in response.content.iter_any():
                            chunks.append(chunk)
                        test = b"".join(chunks).decode()
                        response_data = json.loads(test)
                        # print(response_data)
                        # Handle error response
                        if response.status != 200:
                            error_msg = response_data.get('error', {}).get('message', f"HTTP {response.status}")
                            logger.error(f"[ERROR] [OpenAI-{self.model}] HTTP Error {response.status}:")
                            logger.error(f"   [ERROR] Error message: {error_msg}")
                            # Debug: 429 Too Many Requests
                            if response.status == 429:
                                logger.warning(f"429 Too Many Requests, waiting for 10 seconds")
                                await asyncio.sleep(random.randint(5, 20))
                            
                            raise LLMError(f"HTTP Error {response.status}: {error_msg}")
                        
                        # Use time.perf_counter() for more precise time measurement
                        end_time = time.perf_counter()
                        
                        # Extract finish_reason
                        finish_reason = response_data.get('choices', [{}])[0].get('finish_reason', '')
                        if finish_reason == 'stop':
                            logger.debug(f"[OpenAI-{self.model}] Finish reason: {finish_reason}")
                        else:
                            logger.warning(f"[OpenAI-{self.model}] Finish reason: {finish_reason}")
                            
                        # Extract token usage information
                        usage = response_data.get('usage', {})
                        prompt_tokens = usage.get('prompt_tokens', 0)
                        completion_tokens = usage.get('completion_tokens', 0)
                        total_tokens = usage.get('total_tokens', 0)
                        
                        # Print detailed usage information

                        logger.debug(f"[OpenAI-{self.model}] API call completed:")
                        logger.debug(f"[OpenAI-{self.model}] Elapsed: {end_time - start_time:.2f}s")
                        # If elapsed time is too long
                        if end_time - start_time > 30:
                            logger.warning(f"[OpenAI-{self.model}] Elapsed time too long: {end_time - start_time:.2f}s")
                        logger.debug(f"[OpenAI-{self.model}] Prompt Tokens: {prompt_tokens:,}")
                        logger.debug(f"[OpenAI-{self.model}] Completion Tokens: {completion_tokens:,}")
                        logger.debug(f"[OpenAI-{self.model}] Total Tokens: {total_tokens:,}")

                        # Record current call statistics (if statistics are enabled)
                        if self.enable_stats:
                            self.current_call_stats = {
                                'prompt_tokens': prompt_tokens,
                                'completion_tokens': completion_tokens, 
                                'total_tokens': total_tokens,
                                'duration': end_time - start_time,
                                'timestamp': time.time()
                            }
                            # Add to accumulated statistics
                            self.accumulated_stats['prompt_tokens'] += prompt_tokens
                            self.accumulated_stats['completion_tokens'] += completion_tokens
                            self.accumulated_stats['total_tokens'] += total_tokens
                            self.accumulated_stats['call_count'] += 1
                            self.accumulated_stats['total_duration'] += end_time - start_time
                        
                        content: str = response_data['choices'][0]['message']['content']
                        return content

            except aiohttp.ClientError as e:
                error_time = time.perf_counter()
                logger.error("aiohttp.ClientError: %s", e)
                # logger.error(f"[ERROR] [OpenAI-{self.model}] Request failed:")
                logger.error(f"   [TIME] Duration: {error_time - start_time:.2f}s")
                logger.error(f"   [ERROR] Error message: {str(e)}")
                logger.error(f"retry_num: {retry_num}")
                # raise LLMError(f"Request failed: {str(e)}")
                if retry_num == max_retries - 1:
                    raise LLMError(f"Request failed: {str(e)}")
            except Exception as e:
                error_time = time.perf_counter()
                logger.error("Exception: %s", e)
                logger.error(f"   [TIME] Duration: {error_time - start_time:.2f}s")
                logger.error(f"   [ERROR] Error message: {str(e)}")
                logger.error(f"retry_num: {retry_num}")
                if retry_num == max_retries - 1:
                    raise LLMError(f"Request failed: {str(e)}")

        # Unreachable in practice: the loop always either returns or raises on the
        # final retry attempt. Kept explicit so this stays a valid -> str function.
        raise LLMError(f"Request failed after {max_retries} retries")

    async def test_connection(self) -> bool:
        """
        Test the connection to the OpenRouter API.

        Returns:
            True if connection successful, False otherwise
        """
        try:
            logger.info(f"[INFO] [OpenAI-{self.model}] Testing API connection...")
            # Try a simple generation to test connection
            test_response = await self.generate("Hello", temperature=0.1)
            success = len(test_response) > 0
            if success:
                logger.info(f"[SUCCESS] [OpenAI-{self.model}] API connection test successful")
            else:
                logger.error(f"[ERROR] [OpenAI-{self.model}] API connection test failed: Empty response")
            return success
        except Exception as e:
            logger.error(f"[ERROR] [OpenAI-{self.model}] API connection test failed: {e}")
            return False

    def get_current_call_stats(self) -> Optional[Dict[str, Any]]:
        """Get statistics for the current call"""
        if self.enable_stats:
            return self.current_call_stats
        return None

    def get_accumulated_stats(self) -> Optional[Dict[str, Any]]:
        """Get accumulated statistics"""
        if self.enable_stats:
            return self.accumulated_stats.copy()
        return None
    
    def reset_accumulated_stats(self) -> None:
        """Reset accumulated statistics"""
        if self.enable_stats:
            self.accumulated_stats = {
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'total_tokens': 0,
                'call_count': 0,
                'total_duration': 0.0
            }

    def __repr__(self) -> str:
        """String representation of the provider."""
        return f"OpenAIProvider(model={self.model}, base_url={self.base_url})"