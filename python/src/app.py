"""Command-line Personal AI Assistant using the custom Python vector engine."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Callable, Optional

from src.config import DEFAULT_CONFIG
from src.core.index_manager import VectorIndexManager
from src.services.ingestion_service import ingest_pdf
from src.services.rag_service import ask_documents

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def run_cli(
    storage_path: Optional[str] = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Run the interactive CLI menu loop.

    Args:
        storage_path: Override path for JSON vector persistence.
        input_fn: Injectable input reader for testing.
        output_fn: Injectable output writer for testing.

    Returns:
        Exit code (0 on normal exit).
    """
    active_storage = storage_path or DEFAULT_CONFIG.storage_path

    index = VectorIndexManager(
        algorithm=DEFAULT_CONFIG.default_algorithm,
        options={"metric": DEFAULT_CONFIG.default_metric},
    )

    try:
        index.load(active_storage)
        output_fn(f"Restored {len(index.get_documents())} documents.")
    except FileNotFoundError:
        output_fn("Starting a new collection.")
    except Exception as exc:
        logger.error("Failed to restore vector store from %s: %s", active_storage, exc)
        output_fn(f"\nApplication error: {exc}")
        return 1

    output_fn("\n================================")
    output_fn("       PERSONAL AI ASSISTANT")
    output_fn("================================")

    while True:
        output_fn("\n1. Add PDF document")
        output_fn("2. Ask a question")
        output_fn("3. View documents")
        output_fn("4. Delete a document")
        output_fn("5. Exit")

        choice = input_fn("\nChoose an option: ").strip()

        if choice == "1":
            file_path = input_fn("Enter PDF path: ").strip()
            document_id = input_fn("Enter document ID: ").strip()

            if not file_path or not document_id:
                output_fn("Both fields are required.")
                continue

            if index.has_document(document_id):
                output_fn("This document ID already exists.")
                continue

            if index.has_source(file_path):
                output_fn("This PDF has already been uploaded.")
                continue

            try:
                output_fn("\nProcessing PDF...\n")
                summary = ingest_pdf(
                    index,
                    file_path,
                    document_id,
                    chunk_size=DEFAULT_CONFIG.chunk_size,
                    overlap=DEFAULT_CONFIG.chunk_overlap,
                )
                index.save(active_storage)
                output_fn("\nDocument saved successfully!")
                output_fn(str(summary))
            except Exception as exc:
                output_fn(f"\nCould not process document: {exc}")

        elif choice == "2":
            if len(index.get_documents()) == 0:
                output_fn("Please add a PDF first.")
                continue

            question = input_fn("Enter your question: ").strip()
            if not question:
                output_fn("Question cannot be empty.")
                continue

            try:
                output_fn("\nSearching documents and generating answer...\n")
                result = ask_documents(
                    index,
                    question,
                    k=DEFAULT_CONFIG.default_top_k,
                )

                output_fn("\n========== ANSWER ==========\n")
                output_fn(result["answer"])

                output_fn("\n========== SOURCES ==========\n")
                for source in result["sources"]:
                    output_fn(f"Document: {source['documentId']}")
                    output_fn(f"Chunk: {source['chunkNumber']}")
                    output_fn(f"Content: {source['text']}")
                    output_fn("--------------------------------")
            except Exception as exc:
                output_fn(f"Could not generate answer: {exc}")

        elif choice == "3":
            documents = index.get_documents()
            output_fn("\n========== YOUR DOCUMENTS ==========\n")

            if not documents:
                output_fn("No documents stored.")
                continue

            for doc in documents:
                output_fn(f"Document ID: {doc['documentId']}")
                output_fn(f"File: {doc['source']}")
                output_fn(f"Chunks: {doc['chunks']}/{doc['totalChunks']}")
                output_fn("--------------------------------")

            output_fn(f"Total stored vectors: {index.size}")

        elif choice == "4":
            documents = index.get_documents()
            if not documents:
                output_fn("No documents available to delete.")
                continue

            output_fn("\n========== YOUR DOCUMENTS ==========\n")
            for doc in documents:
                output_fn(f"{doc['documentId']} ({doc['chunks']} chunks)")

            document_id = input_fn("\nEnter document ID to delete: ").strip()
            deleted = index.delete_document(document_id)

            if deleted == 0:
                output_fn("Document not found.")
                continue

            index.save(active_storage)
            output_fn("\nDocument deleted successfully!")
            output_fn(f"Removed {deleted} chunks.")

        elif choice == "5":
            output_fn("\nGoodbye!")
            return 0

        else:
            output_fn("Invalid choice. Please try again.")


def main() -> None:
    _configure_logging()
    # Ensure project root is importable when invoked as `python src/app.py`.
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
