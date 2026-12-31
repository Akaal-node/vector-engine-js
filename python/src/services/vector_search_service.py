"""Bridge service connecting text embeddings to the custom vector index."""

from __future__ import annotations

from typing import Any, Optional

from src.core.index_manager import VectorIndexManager

from .embedding_service import EmbeddingService, embed_document, embed_query


def insert_text(
    index: VectorIndexManager,
    vector_id: str,
    text: str,
    metadata: Optional[dict[str, Any]] = None,
    embedding_service: Optional[EmbeddingService] = None,
) -> str:
    """Embed document text and store the vector alongside its original text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text cannot be empty.")

    vector = (
        embedding_service.embed_document(text)
        if embedding_service is not None
        else embed_document(text)
    )

    merged_metadata = {} if metadata is None else dict(metadata)
    merged_metadata["text"] = text.strip()
    return index.insert(vector_id, vector, merged_metadata)


def search_text(
    index: VectorIndexManager,
    query: str,
    k: int = 5,
    options: Optional[dict[str, Any]] = None,
    embedding_service: Optional[EmbeddingService] = None,
) -> list[dict[str, Any]]:
    """Embed a natural-language query and return the top K matching records."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    query_vector = (
        embedding_service.embed_query(query)
        if embedding_service is not None
        else embed_query(query)
    )

    return index.search(query_vector, k, options=options)
