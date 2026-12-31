"""Local embedding generation service backed by Ollama (nomic-embed-text)."""

from __future__ import annotations

import logging
import math
from typing import Optional

import httpx

from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Calls a local Ollama server to create document and query embeddings.

    Includes:
    - Task prefixes (``search_document:`` and ``search_query:``) required by
      ``nomic-embed-text:latest``.
    - Embedding dimension validation across requests.
    - Simple in-memory caching to avoid duplicate Ollama requests for
      identical inputs.
    """

    def __init__(
        self,
        ollama_url: str = DEFAULT_CONFIG.ollama_url,
        model: str = DEFAULT_CONFIG.embedding_model,
        document_prefix: str = DEFAULT_CONFIG.document_prefix,
        query_prefix: str = DEFAULT_CONFIG.query_prefix,
        timeout: float = DEFAULT_CONFIG.request_timeout,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix
        self.timeout = timeout
        self._client = client
        self._expected_dimensions: Optional[int] = None
        self._cache: dict[tuple[str, str], list[float]] = {}

    def _generate(self, text: str, task: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text cannot be empty.")

        cleaned = text.strip()
        cache_key = (task, cleaned)
        if cache_key in self._cache:
            return list(self._cache[cache_key])

        payload = {
            "model": self.model,
            "prompt": f"{task}: {cleaned}",
        }
        headers = {"Content-Type": "application/json"}
        url = f"{self.ollama_url}/api/embeddings"

        try:
            if self._client is not None:
                response = self._client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(url, headers=headers, json=payload)
        except httpx.RequestError as exc:
            raise ConnectionError(
                f"Could not connect to Ollama at {self.ollama_url}. "
                f"Install and start Ollama, then run: ollama pull {self.model}"
            ) from exc

        if response.status_code == 404:
            raise RuntimeError(
                f"Ollama embedding model '{self.model}' was not found. "
                f"Install it with: ollama pull {self.model}"
            )

        if response.status_code != 200:
            raise RuntimeError(
                f"Ollama embedding failed: {response.status_code} {response.reason_phrase}"
            )

        data = response.json()
        embedding = data.get("embedding") if isinstance(data, dict) else None

        if (
            not isinstance(embedding, list)
            or len(embedding) == 0
            or not all(
                not isinstance(v, bool)
                and isinstance(v, (int, float))
                and math.isfinite(float(v))
                for v in embedding
            )
        ):
            raise ValueError("Invalid embedding received from Ollama.")

        vector = [float(v) for v in embedding]

        if self._expected_dimensions is None:
            self._expected_dimensions = len(vector)
        elif len(vector) != self._expected_dimensions:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self._expected_dimensions}, "
                f"got {len(vector)}."
            )

        self._cache[cache_key] = vector
        return list(vector)

    def embed_document(self, text: str) -> list[float]:
        """Generate an embedding for a document chunk using ``search_document``."""
        return self._generate(text, self.document_prefix)

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a user query using ``search_query``."""
        return self._generate(text, self.query_prefix)

    def clear_cache(self) -> None:
        """Clear the in-memory embedding cache."""
        self._cache.clear()


_default_service = EmbeddingService()


def embed_document(text: str) -> list[float]:
    """Module-level helper to embed a document chunk with default settings."""
    return _default_service.embed_document(text)


def embed_query(text: str) -> list[float]:
    """Module-level helper to embed a query with default settings."""
    return _default_service.embed_query(text)
