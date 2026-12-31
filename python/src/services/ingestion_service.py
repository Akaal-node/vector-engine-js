"""Document ingestion pipeline: PDF -> text -> chunks -> embeddings -> index."""

from __future__ import annotations

import logging
from typing import Any, Optional

from src.config import DEFAULT_CONFIG
from src.core.index_manager import VectorIndexManager

from .chunk_service import chunk_text
from .embedding_service import EmbeddingService
from .pdf_service import extract_pdf_text
from .vector_search_service import insert_text

logger = logging.getLogger(__name__)


def ingest_pdf(
    index: VectorIndexManager,
    file_path: str,
    document_id: str,
    chunk_size: int = DEFAULT_CONFIG.chunk_size,
    overlap: int = DEFAULT_CONFIG.chunk_overlap,
    embedding_service: Optional[EmbeddingService] = None,
) -> dict[str, Any]:
    """Extract, chunk, embed, and index a PDF document."""
    if not document_id or not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("A valid document ID is required.")

    logger.info("Reading PDF: %s", file_path)
    text = extract_pdf_text(file_path)

    logger.info("Creating text chunks (size=%d, overlap=%d)...", chunk_size, overlap)
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    logger.info("Total chunks: %d", len(chunks))

    for i, chunk in enumerate(chunks):
        chunk_id = f"{document_id}-chunk-{i + 1}"
        insert_text(
            index,
            chunk_id,
            chunk,
            metadata={
                "documentId": document_id,
                "chunkNumber": i + 1,
                "totalChunks": len(chunks),
                "source": file_path,
            },
            embedding_service=embedding_service,
        )
        logger.info("Stored chunk %d/%d", i + 1, len(chunks))

    return {
        "documentId": document_id,
        "totalCharacters": len(text),
        "totalChunks": len(chunks),
        "storedVectors": len(chunks),
    }
