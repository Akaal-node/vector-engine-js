"""Word-based overlapping text chunking service."""

from __future__ import annotations


def chunk_text(
    text: str,
    chunk_size: int = 120,
    overlap: int = 20,
) -> list[str]:
    """Split text into overlapping word-based chunks.

    Preserves the original JavaScript defaults: 120 words per chunk with
    20 words of overlap.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text cannot be empty.")

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or overlap < 0
        or overlap >= chunk_size
    ):
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")

    words = text.strip().split()
    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step

    return chunks
