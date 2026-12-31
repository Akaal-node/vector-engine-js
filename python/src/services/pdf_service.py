"""PDF text extraction service built on PyMuPDF (fitz)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

import pymupdf

logger = logging.getLogger(__name__)


def extract_pdf_text(file_path: Union[str, Path]) -> str:
    """Extract selectable text from a PDF file.

    Args:
        file_path: Path to the PDF file on disk.

    Returns:
        Trimmed text concatenated across all pages.

    Raises:
        ValueError: If path is empty, file is empty, or no readable text exists.
        FileNotFoundError: If the PDF file does not exist.
        RuntimeError: If PyMuPDF fails to parse the PDF.
    """
    if not file_path or not isinstance(file_path, (str, Path)):
        raise ValueError("A valid PDF file path is required.")

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    if path.stat().st_size == 0:
        raise ValueError("PDF file is empty.")

    try:
        with pymupdf.open(path) as document:
            pages = [page.get_text("text") for page in document]
    except Exception as exc:
        logger.error("Failed to extract text from PDF %s: %s", path, exc)
        raise RuntimeError(f"Failed to read PDF '{path}': {exc}") from exc

    text = "\n".join(pages).strip()
    if not text:
        raise ValueError("No readable text found in this PDF.")

    return text
