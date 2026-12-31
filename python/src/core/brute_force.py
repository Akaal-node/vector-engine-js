"""Exact brute-force vector search index."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .distance import (
    DISTANCE_METRICS,
    VectorLike,
    magnitude,
    validate_vector,
)


def _validate_id(vector_id: str) -> None:
    if not isinstance(vector_id, str) or not vector_id.strip():
        raise TypeError("Vector ID must be a non-empty string.")


def _validate_metadata(metadata: Optional[dict[str, Any]]) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise TypeError("Metadata must be a dictionary.")
    return dict(metadata)


class BruteForceIndex:
    """Exact nearest-neighbor search by scanning every stored vector."""

    def __init__(self, metric: str = "cosine") -> None:
        if metric not in DISTANCE_METRICS:
            raise ValueError(f"Unsupported distance metric: {metric}")

        self.metric = metric
        self.distance_function = DISTANCE_METRICS[metric]
        self._records: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
        self.dimensions: Optional[int] = None

    def insert(
        self,
        vector_id: str,
        vector: VectorLike,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Insert or overwrite a vector record by ID."""
        _validate_id(vector_id)
        validate_vector(vector)
        meta = _validate_metadata(metadata)

        arr = np.array(vector, dtype=np.float64, copy=True)

        if self.dimensions is not None and arr.shape[0] != self.dimensions:
            raise ValueError("Vector dimensions do not match the index.")

        if self.metric == "cosine" and magnitude(arr) == 0.0:
            raise ValueError("Zero vectors are not supported with cosine distance.")

        if self.dimensions is None:
            self.dimensions = int(arr.shape[0])

        # Dict assignment replaces an existing ID, matching JS Map.set.
        self._records[vector_id] = (arr, meta)
        return vector_id

    def search(self, query_vector: VectorLike, k: int = 5) -> list[dict[str, Any]]:
        """Compare the query vector against every stored vector and return top K."""
        validate_vector(query_vector, "Query vector")

        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("K must be a positive integer.")

        query = np.asarray(query_vector, dtype=np.float64)

        if self.dimensions is not None and query.shape[0] != self.dimensions:
            raise ValueError("Query vector dimensions do not match the index.")

        if self.metric == "cosine" and magnitude(query) == 0.0:
            raise ValueError("Query vector cannot be zero for cosine distance.")

        results: list[dict[str, Any]] = []
        distance_fn = self.distance_function

        for vector_id, (vec, meta) in self._records.items():
            dist = distance_fn(query, vec)
            results.append(
                {
                    "id": vector_id,
                    "distance": dist,
                    "metadata": dict(meta),
                }
            )

        results.sort(key=lambda item: (item["distance"], item["id"]))
        return results[:k]

    def delete(self, vector_id: str) -> bool:
        """Delete a vector by ID. Returns True if it existed."""
        if vector_id in self._records:
            del self._records[vector_id]
            return True
        return False

    def clear(self) -> None:
        """Remove all stored vectors and reset dimensionality."""
        self._records.clear()
        self.dimensions = None

    @property
    def size(self) -> int:
        """Return the number of vectors stored in the index."""
        return len(self._records)
