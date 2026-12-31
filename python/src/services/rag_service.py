"""Retrieval-Augmented Generation (RAG) orchestration service."""

from __future__ import annotations

from typing import Any, Optional

from src.config import DEFAULT_CONFIG
from src.core.index_manager import VectorIndexManager

from .embedding_service import EmbeddingService
from .llm_service import LLMService, generate_answer
from .vector_search_service import search_text


def ask_documents(
    index: VectorIndexManager,
    question: str,
    k: int = DEFAULT_CONFIG.default_top_k,
    embedding_service: Optional[EmbeddingService] = None,
    llm_service: Optional[LLMService] = None,
) -> dict[str, Any]:
    """Retrieve the top K relevant chunks and generate a grounded answer."""
    retrieved_documents = search_text(
        index,
        question,
        k=k,
        embedding_service=embedding_service,
    )

    if llm_service is not None:
        answer = llm_service.generate_answer(question, retrieved_documents)
    else:
        answer = generate_answer(question, retrieved_documents)

    sources = [
        {
            "number": idx + 1,
            "id": doc["id"],
            "documentId": (doc.get("metadata") or {}).get("documentId", "Unknown"),
            "chunkNumber": (doc.get("metadata") or {}).get("chunkNumber", "Unknown"),
            "file": (doc.get("metadata") or {}).get("source", "Unknown"),
            "distance": doc["distance"],
            "text": (doc.get("metadata") or {}).get("text", ""),
        }
        for idx, doc in enumerate(retrieved_documents)
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }
