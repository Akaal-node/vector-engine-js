"""Central manager coordinating vector indexes, records, rebuilds, and persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional, Union

from .brute_force import BruteForceIndex
from .distance import VectorLike
from .hnsw import HNSWIndex
from .kd_tree import KDTreeIndex

logger = logging.getLogger(__name__)

INDEX_TYPES: dict[str, type[Any]] = {
    "bruteForce": BruteForceIndex,
    "kdTree": KDTreeIndex,
    "hnsw": HNSWIndex,
}


def _normalize_options(algorithm: str, options: dict[str, Any]) -> dict[str, Any]:
    """Convert JS-style camelCase option keys to Python constructor kwargs."""
    normalized: dict[str, Any] = {}
    if "metric" in options:
        normalized["metric"] = options["metric"]

    if algorithm == "hnsw":
        if "M" in options:
            normalized["M"] = options["M"]
        if "efConstruction" in options:
            normalized["ef_construction"] = options["efConstruction"]
        elif "ef_construction" in options:
            normalized["ef_construction"] = options["ef_construction"]
        if "efSearch" in options:
            normalized["ef_search"] = options["efSearch"]
        elif "ef_search" in options:
            normalized["ef_search"] = options["ef_search"]
        if "random" in options:
            normalized["random"] = options["random"]

    return normalized


def _serializable_options(options: dict[str, Any]) -> dict[str, Any]:
    """Strip non-JSON-serializable options (such as custom random callables)."""
    return {
        key: value
        for key, value in options.items()
        if isinstance(value, (str, int, float, bool)) or value is None
    }


def _to_vector_list(vector: VectorLike) -> list[float]:
    if hasattr(vector, "tolist"):
        return [float(x) for x in vector.tolist()]
    return [float(x) for x in vector]


class VectorIndexManager:
    """Manages vector records and delegates indexing to BruteForce, KDTree, or HNSW.

    Preserves the exact JSON persistence schema (``version: 1``) of the original
    JavaScript implementation so data files remain interoperable.
    """

    def __init__(
        self,
        algorithm: str = "bruteForce",
        options: Optional[dict[str, Any]] = None,
    ) -> None:
        if algorithm not in INDEX_TYPES:
            raise ValueError(f"Unsupported index algorithm: {algorithm}")

        if options is None:
            opts: dict[str, Any] = {}
        elif isinstance(options, dict):
            opts = dict(options)
        else:
            raise TypeError("Index options must be a dictionary.")

        self.algorithm = algorithm
        self._index_class = INDEX_TYPES[algorithm]
        self._options = opts
        self._records: dict[str, dict[str, Any]] = {}
        self._index = self._build_index(opts)

    def _build_index(self, options: dict[str, Any]) -> Any:
        kwargs = _normalize_options(self.algorithm, options)
        return self._index_class(**kwargs)

    def insert(
        self,
        vector_id: str,
        vector: VectorLike,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Insert a new vector record. Raises ValueError if the ID already exists."""
        if vector_id in self._records:
            raise ValueError(f"Vector ID {vector_id} already exists.")

        meta = {} if metadata is None else dict(metadata)
        vec_list = _to_vector_list(vector)
        result = self._index.insert(vector_id, vec_list, meta)
        self._records[vector_id] = {
            "vector": vec_list,
            "metadata": meta,
        }
        return result

    def search(
        self,
        query_vector: VectorLike,
        k: int = 5,
        options: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Search the underlying index for the nearest K vectors."""
        if options is None:
            return self._index.search(query_vector, k)

        if self.algorithm == "hnsw":
            ef_search = options.get("efSearch", options.get("ef_search"))
            return self._index.search(query_vector, k, ef_search=ef_search)

        return self._index.search(query_vector, k)

    def update(
        self,
        vector_id: str,
        vector: VectorLike,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Update an existing record and rebuild the index atomically."""
        existing = self._records.get(vector_id)
        if existing is None:
            raise ValueError(f"Vector ID {vector_id} does not exist.")

        updated_records = {
            rid: {"vector": list(rec["vector"]), "metadata": dict(rec["metadata"])}
            for rid, rec in self._records.items()
        }
        updated_records[vector_id] = {
            "vector": _to_vector_list(vector),
            "metadata": dict(existing["metadata"]) if metadata is None else dict(metadata),
        }

        self._rebuild_index(updated_records)
        return vector_id

    def delete(self, vector_id: str) -> bool:
        """Delete a single vector record and rebuild the index."""
        if vector_id not in self._records:
            return False

        updated_records = {
            rid: {"vector": list(rec["vector"]), "metadata": dict(rec["metadata"])}
            for rid, rec in self._records.items()
            if rid != vector_id
        }
        self._rebuild_index(updated_records)
        return True

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks belonging to ``document_id`` and rebuild the index."""
        updated_records: dict[str, dict[str, Any]] = {}
        deleted_chunks = 0

        for rid, rec in self._records.items():
            if rec["metadata"].get("documentId") == document_id:
                deleted_chunks += 1
            else:
                updated_records[rid] = {
                    "vector": list(rec["vector"]),
                    "metadata": dict(rec["metadata"]),
                }

        if deleted_chunks == 0:
            return 0

        self._rebuild_index(updated_records)
        return deleted_chunks

    def _rebuild_index(self, records: dict[str, dict[str, Any]]) -> None:
        new_index = self._build_index(self._options)
        for rid, rec in records.items():
            new_index.insert(rid, rec["vector"], rec["metadata"])

        self._index = new_index
        self._records = records

    def has_document(self, document_id: str) -> bool:
        """Return True if any stored record belongs to ``document_id``."""
        return any(
            rec["metadata"].get("documentId") == document_id
            for rec in self._records.values()
        )

    def has_source(self, file_path: str) -> bool:
        """Return True if a PDF from ``file_path`` has already been indexed."""
        target = str(Path(file_path).resolve()).lower()
        for rec in self._records.values():
            source = rec["metadata"].get("source")
            if isinstance(source, str) and str(Path(source).resolve()).lower() == target:
                return True
        return False

    def get_documents(self) -> list[dict[str, Any]]:
        """Return summary metadata for all indexed documents."""
        documents: dict[str, dict[str, Any]] = {}

        for rec in self._records.values():
            metadata = rec["metadata"]
            document_id = metadata.get("documentId")
            if not document_id:
                continue

            if document_id not in documents:
                documents[document_id] = {
                    "documentId": document_id,
                    "source": metadata.get("source", "Unknown"),
                    "totalChunks": metadata.get("totalChunks", 0),
                    "chunks": 0,
                }
            documents[document_id]["chunks"] += 1

        return list(documents.values())

    def save(self, file_path: Union[str, Path] = "./data/vectors.json") -> Path:
        """Persist all vector records and configuration to a JSON file."""
        path = Path(file_path)
        payload = {
            "version": 1,
            "algorithm": self.algorithm,
            "options": _serializable_options(self._options),
            "records": [
                {
                    "id": rid,
                    "vector": rec["vector"],
                    "metadata": rec["metadata"],
                }
                for rid, rec in self._records.items()
            ],
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Saved %d vectors to %s", self.size, path)
        return path

    def load(self, file_path: Union[str, Path] = "./data/vectors.json") -> int:
        """Restore vector records from JSON and rebuild the active index."""
        path = Path(file_path)
        content = path.read_text(encoding="utf-8")
        data = json.loads(content)

        if (
            not isinstance(data, dict)
            or data.get("version") != 1
            or data.get("algorithm") != self.algorithm
            or not isinstance(data.get("records"), list)
        ):
            raise ValueError("Invalid or incompatible vector data file.")

        restored_options = data.get("options", self._options)
        if not isinstance(restored_options, dict):
            raise ValueError("Invalid saved index options.")

        # Preserve any non-serializable runtime option such as a deterministic RNG.
        merged_options = dict(restored_options)
        if "random" in self._options and "random" not in merged_options:
            merged_options["random"] = self._options["random"]

        new_index = self._build_index(merged_options)
        new_records: dict[str, dict[str, Any]] = {}

        for record in data["records"]:
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("id"), str)
                or not isinstance(record.get("vector"), list)
                or record["id"] in new_records
            ):
                raise ValueError("Invalid vector record in saved file.")

            metadata = record.get("metadata")
            meta = {} if metadata is None else dict(metadata)
            vec_list = _to_vector_list(record["vector"])

            new_index.insert(record["id"], vec_list, meta)
            new_records[record["id"]] = {
                "vector": vec_list,
                "metadata": meta,
            }

        self._options = merged_options
        self._index = new_index
        self._records = new_records
        logger.info("Loaded %d vectors from %s", self.size, path)
        return self.size

    @property
    def size(self) -> int:
        """Return total number of stored vector records."""
        return len(self._records)

    def get_stats(self) -> dict[str, Any]:
        """Return manager-level and index-level statistics."""
        details = (
            self._index.get_stats()
            if hasattr(self._index, "get_stats")
            else None
        )
        return {
            "algorithm": self.algorithm,
            "size": self.size,
            "details": details,
        }
