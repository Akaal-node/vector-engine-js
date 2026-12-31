"""Tests for PDF extraction (PyMuPDF) and overlapping word chunking."""

import pymupdf
import pytest

from src.services.chunk_service import chunk_text
from src.services.pdf_service import extract_pdf_text


def test_extract_pdf_text(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello from PyMuPDF vector search test document.")
    doc.save(pdf_path)
    doc.close()

    text = extract_pdf_text(pdf_path)
    assert "Hello from PyMuPDF" in text


def test_extract_pdf_missing_and_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pdf_text(tmp_path / "does_not_exist.pdf")

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        extract_pdf_text(empty_pdf)


def test_chunk_text_overlap_and_defaults():
    words = [f"w{i}" for i in range(250)]
    text = " ".join(words)
    chunks = chunk_text(text)

    assert len(chunks) == 3
    c1 = chunks[0].split()
    c2 = chunks[1].split()
    assert len(c1) == 120
    assert len(c2) == 120
    assert c1[-20:] == c2[:20]


def test_chunk_text_validation():
    with pytest.raises(ValueError, match="empty"):
        chunk_text("   ")
    with pytest.raises(ValueError, match="positive"):
        chunk_text("hello", chunk_size=0)
    with pytest.raises(ValueError, match="Overlap"):
        chunk_text("hello", chunk_size=10, overlap=10)
