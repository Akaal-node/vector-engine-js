"""Balanced KD-Tree index with exact branch pruning for L1 and L2 metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .distance import (
    VectorLike,
    euclidean_distance,
    manhattan_distance,
    validate_vector,
)

KD_TREE_METRICS = {
    "euclidean": euclidean_distance,
    "manhattan": manhattan_distance,
}


@dataclass
class _KDRecord:
    id: str
    vector: np.ndarray
    metadata: dict[str, Any]


@dataclass
class _KDNode:
    record: _KDRecord
    axis: int
    left: Optional["_KDNode"] = None
    right: Optional["_KDNode"] = None


def _build_tree(
    records: list[_KDRecord],
    depth: int,
    dimensions: int,
) -> Optional[_KDNode]:
    if not records:
        return None

    axis = depth % dimensions
    records.sort(key=lambda rec: (float(rec.vector[axis]), rec.id))

    middle = len(records) // 2
    return _KDNode(
        record=records[middle],
        axis=axis,
        left=_build_tree(records[:middle], depth + 1, dimensions),
        right=_build_tree(records[middle + 1 :], depth + 1, dimensions),
    )


class KDTreeIndex:
    """Exact nearest-neighbor search using a balanced KD-Tree with pruning.

    Matches the original JavaScript implementation by supporting Euclidean
    and Manhattan distance metrics and rebuilding the balanced tree on
    insert/update/delete.
    """

    def __init__(self, metric: str = "euclidean") -> None:
        if metric not in KD_TREE_METRICS:
            raise ValueError(f"KD-Tree does not support metric: {metric}")

        self.metric = metric
        self.distance_function = KD_TREE_METRICS[metric]
        self._records: dict[str, _KDRecord] = {}
        self.root: Optional[_KDNode] = None
        self.dimensions: Optional[int] = None
        self.last_search_stats: dict[str, int] = {
            "visitedNodes": 0,
            "totalVectors": 0,
        }

    def insert(
        self,
        vector_id: str,
        vector: VectorLike,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Insert or update a vector and rebuild the balanced KD-Tree."""
        if not isinstance(vector_id, str) or not vector_id.strip():
            raise TypeError("Vector ID must be a non-empty string.")

        validate_vector(vector)

        if metadata is None:
            meta: dict[str, Any] = {}
        elif isinstance(metadata, dict):
            meta = dict(metadata)
        else:
            raise TypeError("Metadata must be a dictionary.")

        arr = np.array(vector, dtype=np.float64, copy=True)

        if self.dimensions is not None and arr.shape[0] != self.dimensions:
            raise ValueError("Vector dimensions do not match the index.")

        if self.dimensions is None:
            self.dimensions = int(arr.shape[0])

        self._records[vector_id] = _KDRecord(
            id=vector_id,
            vector=arr,
            metadata=meta,
        )
        self.rebuild()
        return vector_id

    def rebuild(self) -> None:
        """Rebuild the balanced tree from the current record map."""
        if not self._records:
            self.root = None
            self.dimensions = None
            return

        assert self.dimensions is not None
        self.root = _build_tree(
            list(self._records.values()),
            0,
            self.dimensions,
        )

    def search(self, query_vector: VectorLike, k: int = 5) -> list[dict[str, Any]]:
        """Perform exact nearest-neighbor search with branch pruning."""
        validate_vector(query_vector, "Query vector")

        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("K must be a positive integer.")

        if not self._records:
            self.last_search_stats = {
                "visitedNodes": 0,
                "totalVectors": 0,
            }
            return []

        query = np.asarray(query_vector, dtype=np.float64)

        if query.shape[0] != self.dimensions:
            raise ValueError("Query vector dimensions do not match the index.")

        candidates: list[dict[str, Any]] = []
        visited_nodes = 0
        distance_fn = self.distance_function

        def add_candidate(candidate: dict[str, Any]) -> None:
            candidates.append(candidate)
            candidates.sort(key=lambda item: (item["distance"], item["id"]))
            if len(candidates) > k:
                candidates.pop()

        def search_node(node: Optional[_KDNode]) -> None:
            nonlocal visited_nodes
            if node is None:
                return

            visited_nodes += 1
            record = node.record

            dist = distance_fn(query, record.vector)
            add_candidate(
                {
                    "id": record.id,
                    "distance": dist,
                    "metadata": dict(record.metadata),
                }
            )

            axis_diff = float(query[node.axis] - record.vector[node.axis])
            if axis_diff <= 0.0:
                near_branch, far_branch = node.left, node.right
            else:
                near_branch, far_branch = node.right, node.left

            search_node(near_branch)

            worst_distance = (
                math.inf if len(candidates) < k else candidates[k - 1]["distance"]
            )
            min_possible_distance = abs(axis_diff)

            if min_possible_distance <= worst_distance:
                search_node(far_branch)

        search_node(self.root)

        self.last_search_stats = {
            "visitedNodes": visited_nodes,
            "totalVectors": len(self._records),
        }
        return candidates

    def delete(self, vector_id: str) -> bool:
        """Delete a vector by ID and rebuild the tree if present."""
        if vector_id not in self._records:
            return False
        del self._records[vector_id]
        self.rebuild()
        return True

    def clear(self) -> None:
        """Clear all stored vectors and reset the tree."""
        self._records.clear()
        self.root = None
        self.dimensions = None
        self.last_search_stats = {
            "visitedNodes": 0,
            "totalVectors": 0,
        }

    @property
    def size(self) -> int:
        """Return the number of vectors stored in the index."""
        return len(self._records)
