"""Central configuration for the Python Vector Engine & Personal AI Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AppConfig:
    """Application settings with environment variable overrides."""

    ollama_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "qwen3.5:2b-q4_K_M")
    )
    storage_path: str = field(
        default_factory=lambda: os.getenv("VECTOR_STORAGE_PATH", "./data/vectors.json")
    )
    default_algorithm: str = field(
        default_factory=lambda: os.getenv("VECTOR_ALGORITHM", "bruteForce")
    )
    default_metric: str = field(
        default_factory=lambda: os.getenv("VECTOR_METRIC", "cosine")
    )
    chunk_size: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE", "120"))
    )
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "20"))
    )
    default_top_k: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "3"))
    )
    llm_temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2"))
    )
    request_timeout: float = field(
        default_factory=lambda: float(os.getenv("OLLAMA_TIMEOUT", "120.0"))
    )
    document_prefix: str = "search_document"
    query_prefix: str = "search_query"


DEFAULT_CONFIG = AppConfig()
