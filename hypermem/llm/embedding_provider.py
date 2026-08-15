"""Embedding provider for converting text to vector embeddings.

Provides HTTP-based client for embedding APIs (e.g., Qwen3-Embedding models).
Includes cosine similarity computation and automatic retry logic for resilience.
"""

from __future__ import annotations

import time

import numpy as np
import requests
from numpy.typing import NDArray
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from hypermem.utils.logger import StructuredLogger

logger = StructuredLogger(__name__)


class EmbeddingProvider:
    """Client for remote embedding service via HTTP API.

    Converts text to embeddings using Qwen3-Embedding or compatible API.
    Includes automatic retry logic with exponential backoff and cosine similarity.

    Attributes:
        base_url: HTTP endpoint for embedding requests (e.g., http://localhost:11000/v1/embeddings).
        model_name: Name of the embedding model (e.g., Qwen3-Embedding-4B).
        timeout: Request timeout in seconds (default: 120).
        max_retries: Maximum retry attempts on connection failures (default: 5).
        session: Requests session with retry strategy configured.
    """

    def __init__(
        self, base_url: str, model_name: str, timeout: int = 120, max_retries: int = 5
    ) -> None:
        """Initialize embedding provider.

        Args:
            base_url: HTTP endpoint for the embedding API.
            model_name: Model name to use (validated to contain 'Qwen3').
            timeout: Request timeout in seconds.
            max_retries: Number of retry attempts.
        """
        self.base_url = base_url
        self.model_name = model_name
        self.timeout = timeout
        self.max_retries = max_retries
        
        # Create a session with retry mechanism
        self.session = requests.Session()
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=1,  # 1, 2, 4, 8, 16 seconds wait
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def cosine_similarity(
        self, query_vec: NDArray[np.float64], doc_vecs: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """
        Calculates cosine similarity between a query vector and multiple document vectors.

        Args:
            query_vec: A 1D numpy array for the query.
            doc_vecs: A 2D numpy array where each row is a document vector.

        Returns:
            A 1D numpy array of cosine similarity scores.
        """
        # Calculate dot product
        dot_product = np.dot(doc_vecs, query_vec)

        # Calculate norms
        query_norm = np.linalg.norm(query_vec)
        doc_norms = np.linalg.norm(doc_vecs, axis=1)

        # Calculate cosine similarity, handling potential division by zero
        denominator = query_norm * doc_norms
        # Replace 0s in denominator with a small number to avoid division by zero
        denominator[denominator == 0] = 1e-9
        
        similarity_scores: NDArray[np.float64] = dot_product / denominator

        return similarity_scores
        
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Convert a batch of text strings to embeddings.

        Sends texts to the embedding API and retrieves their vector representations.
        Automatically retries on connection errors with exponential backoff.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (each is a list of floats).

        Raises:
            ValueError: If model is not a Qwen3-Embedding variant.
            RuntimeError: If all retry attempts fail.
        """
        if 'Qwen3' not in self.model_name:
            raise ValueError(f"Model {self.model_name} is not supported, only Qwen3-Embedding series models is supported")

        # Manual retry logic (handles connection interruption and other exceptions)
        last_exception: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self.session.post(
                    self.base_url, 
                    json={"input": texts, "model": self.model_name},
                    timeout=self.timeout
                )
                response.raise_for_status()
                result = response.json()
                vectors = [item['embedding'] for item in result['data']]
                return vectors
            except (requests.exceptions.ConnectionError, 
                    requests.exceptions.Timeout,
                    requests.exceptions.ChunkedEncodingError) as e:
                last_exception = e
                wait_time = 2 ** attempt  # Exponential backoff: 1, 2, 4, 8, 16 seconds
                logger.error(f"    [!] Connection failed (attempt {attempt + 1}/{self.max_retries}), retrying in {wait_time}s: {str(e)[:50]}")
                time.sleep(wait_time)
            except Exception as e:
                # Raise other errors directly
                raise e
        
        # All retries exhausted
        if last_exception is not None:
            raise last_exception
        raise RuntimeError(f"Embedding request failed after {self.max_retries} retries")

if __name__ == "__main__":
    inputs = [
        "Tom moved here from his hometown last month",
        "Frank's hometown is Switzerland",
    ]

    reranker = EmbeddingProvider(base_url="http://0.0.0.0:11000/v1/embeddings", model_name="Qwen3-Embedding-4B")
    logger.info(reranker.embed(inputs))