"""Qwen3-Reranker provider via the vLLM HTTP completions API.

Relevance is read out of a single generated token: the model is asked whether a document meets
a query, and the returned "yes" and "no" logprobs are exponentiated and normalised, so the
score is `yes_prob / (yes_prob + no_prob)` and lands in [0.0, 1.0].

The scoring parameters deliberately match Qwen's own reference usage rather than more common
defaults. Requests ask for the top 20 logprobs, not 5, because "yes" or "no" can fall outside a
narrower window; and when either token is missing from that window it is assigned a logprob of
-10, not -100, which keeps an absent token merely unlikely instead of numerically zero. Both
choices change scores, so diverging from them makes results incomparable with upstream.

Reference: https://huggingface.co/Qwen/Qwen3-Reranker-4B
"""

from __future__ import annotations

import math
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from hypermem.utils.logger import StructuredLogger

logger = StructuredLogger(__name__)


class RerankerProvider:
    """HTTP client for Qwen3-Reranker relevance scoring via vLLM API.

    Scores query-document pairs using the Qwen3-Reranker model to determine
    relevance. Uses logprob-based probability extraction for "yes" tokens.

    Attributes:
        base_url: vLLM server endpoint (e.g., http://localhost:8000).
        model_name: Reranker model name (must contain 'Qwen3').
        timeout: Request timeout in seconds (default: 120).
        max_retries: Maximum retry attempts on connection failures (default: 10).
        session: Requests session with retry strategy.
    """

    def __init__(
        self, base_url: str, model_name: str, timeout: int = 120, max_retries: int = 10
    ) -> None:
        """Initialize reranker provider.

        Args:
            base_url: HTTP endpoint for vLLM server.
            model_name: Model name (validated to contain 'Qwen3').
            timeout: Request timeout in seconds.
            max_retries: Retry attempts on connection failure.
        """
        self.base_url = base_url
        self.model_name = model_name
        self.timeout = timeout
        self.max_retries = max_retries

        # Create a session with retry mechanism
        self.session = requests.Session()
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def rerank(
        self, queries: list[str], docs: list[str], instruction: str | None = None
    ) -> list[float]:
        """Score relevance of documents for queries using Qwen3-Reranker.

        Sends batch query-document pairs to the reranker API and extracts
        relevance scores from the "yes" token logprobs. Includes automatic
        retry logic with exponential backoff.

        Args:
            queries: List of query strings (parallel to docs).
            docs: List of document strings (parallel to queries).
            instruction: Optional custom instruction for relevance (defaults to standard).

        Returns:
            List of relevance scores (0.0-1.0) where 1.0 is most relevant.

        Raises:
            ValueError: If model is not a Qwen3-Reranker variant.
            ConnectionError: If all retry attempts fail.
        """
        if 'Qwen3' not in self.model_name:
            raise ValueError(f"Model {self.model_name} is not supported, only Qwen3-Reranker series models is supported")

        prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if instruction is None:
            instruction = "Given a user's question and a text passage, determine if the passage contains specific information that directly answers the question. A relevant passage should provide a clear and precise answer, not just be on the same topic."

        # Build prompts
        prompts = []
        for query, doc in zip(queries, docs):
            prompt = f"{prefix}<Instruct>: {instruction}\n\n<Query>: {query}\n\n<Document>: {doc}{suffix}"
            prompts.append(prompt)

        # Use completions API with logprobs (official: logprobs=20)
        completions_url = self.base_url.rstrip('/') + '/v1/completions'

        last_exception: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self.session.post(
                    completions_url,
                    json={
                        "model": self.model_name,
                        "prompt": prompts,
                        "max_tokens": 1,
                        "logprobs": 20,  # Official uses 20
                        "temperature": 0,
                    },
                    timeout=self.timeout
                )
                response.raise_for_status()
                result = response.json()

                scores = []
                for choice in result['choices']:
                    top_logprobs = choice.get('logprobs', {}).get('top_logprobs', [{}])[0]
                    # Official default: -10 when token not found
                    yes_logprob = top_logprobs.get('yes', -10)
                    no_logprob = top_logprobs.get('no', -10)
                    yes_prob = math.exp(yes_logprob)
                    no_prob = math.exp(no_logprob)
                    score = yes_prob / (yes_prob + no_prob) if (yes_prob + no_prob) > 0 else 0
                    scores.append(score)
                return scores

            except (requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout,
                    requests.exceptions.ChunkedEncodingError) as e:
                last_exception = e
                wait_time = 2 ** attempt
                logger.error(f"    [!] Reranker connection failed (attempt {attempt + 1}/{self.max_retries}), retrying in {wait_time}s: {str(e)[:50]}")
                time.sleep(wait_time)
            except Exception as e:
                raise e

        raise ConnectionError(f"Reranker service connection failed after {self.max_retries} retries: {str(last_exception)}")
