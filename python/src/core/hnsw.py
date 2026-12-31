"""Hierarchical Navigable Small World (HNSW) approximate vector search index."""

from __future__ import annotations

import math
import random as stdlib_random
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from .distance import DISTANCE_METRICS, VectorLike, validate_vector
from .priority_queue import PriorityQueue


def _compare_distance(a: dict[str, Any], b: dict[str, Any]) -> int:
    if a["distance"] < b["distance"]:
        return -1
    if a["distance"] > b["distance"]:
        return 1
    if a["id"] < b["id"]:
        return -1
    if a["id"] > b["id"]:
        return 1
    return 0


def _compare_worst_first(a: dict[str, Any], b: dict[str, Any]) -> int:
    return _compare_distance(b, a)


@dataclass
class _HNSWNode:
    id: str
    vector: np.ndarray
    metadata: dict[str, Any]
    level: int
    neighbors: list[set[str]] = field(default_factory=list)


class HNSWIndex:
    """Custom multilayer HNSW graph index for approximate nearest-neighbor search.

    Preserves the exact architecture and configuration options of the original
    JavaScript implementation (``metric``, ``M``, ``efConstruction``,
    ``efSearch``, and injectable ``random`` generator).
    """

    def __init__(
        self,
        metric: str = "cosine",
        M: int = 8,
        ef_construction: int = 100,
        ef_search: int = 50,
        random: Optional[Callable[[], float]] = None,
    ) -> None:
        if metric not in DISTANCE_METRICS:
            raise ValueError(f"Unsupported metric: {metric}")

        if isinstance(M, bool) or not isinstance(M, int) or M < 2:
            raise ValueError("M must be an integer greater than or equal to 2.")

        if (
            isinstance(ef_construction, bool)
            or not isinstance(ef_construction, int)
            or ef_construction < 1
        ):
            raise ValueError("efConstruction must be a positive integer.")

        if (
            isinstance(ef_search, bool)
            or not isinstance(ef_search, int)
            or ef_search < 1
        ):
            raise ValueError("efSearch must be a positive integer.")

        rng = stdlib_random.random if random is None else random
        if not callable(rng):
            raise TypeError("Random generator must be a callable.")

        self.metric = metric
        self.distance_function = DISTANCE_METRICS[metric]
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.random = rng

        self.nodes: dict[str, _HNSWNode] = {}
        self.entry_point: Optional[str] = None
        self.max_level: int = -1
        self.dimensions: Optional[int] = None

    def _random_level(self) -> int:
        random_value = self.random()
        if (
            isinstance(random_value, bool)
            or not isinstance(random_value, (int, float))
            or not math.isfinite(random_value)
            or random_value < 0.0
            or random_value > 1.0
        ):
            raise ValueError("Random generator must return a number between 0 and 1.")

        safe_random = max(sys.float_info.min, float(random_value))
        return int(math.floor(-math.log(safe_random) / math.log(self.M)))

    def _create_node(
        self,
        node_id: str,
        vector: np.ndarray,
        metadata: dict[str, Any],
        level: int,
    ) -> _HNSWNode:
        if not isinstance(node_id, str) or not node_id.strip():
            raise TypeError("Node ID must be a non-empty string.")
        if isinstance(level, bool) or not isinstance(level, int) or level < 0:
            raise ValueError("Node level must be non-negative.")

        return _HNSWNode(
            id=node_id,
            vector=vector.copy(),
            metadata=dict(metadata),
            level=level,
            neighbors=[set() for _ in range(level + 1)],
        )

    def _validate_query(self, query: np.ndarray, layer: int) -> None:
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise ValueError("Layer must be a non-negative integer.")

        if self.dimensions is not None and query.shape[0] != self.dimensions:
            raise ValueError("Query dimensions do not match index.")

        if self.metric == "cosine" and np.all(query == 0.0):
            raise ValueError("Zero query vector is invalid for cosine distance.")

    def _greedy_search(
        self,
        query: np.ndarray,
        entry_point_id: str,
        layer: int,
    ) -> tuple[str, float, _HNSWNode]:
        self._validate_query(query, layer)

        current = self.nodes.get(entry_point_id)
        if current is None:
            raise ValueError("Entry point does not exist.")
        if current.level < layer:
            raise ValueError("Entry point does not exist in this layer.")

        distance_fn = self.distance_function
        current_distance = distance_fn(query, current.vector)

        while True:
            improved = False

            for neighbor_id in current.neighbors[layer]:
                neighbor = self.nodes.get(neighbor_id)
                if neighbor is None or neighbor.level < layer:
                    continue

                dist = distance_fn(query, neighbor.vector)
                if dist < current_distance or (
                    dist == current_distance and neighbor.id < current.id
                ):
                    current = neighbor
                    current_distance = dist
                    improved = True

            if not improved:
                break

        return current.id, current_distance, current

    def _search_layer(
        self,
        query: np.ndarray,
        entry_points: list[str],
        ef: int,
        layer: int,
    ) -> list[dict[str, Any]]:
        self._validate_query(query, layer)

        if isinstance(ef, bool) or not isinstance(ef, int) or ef < 1:
            raise ValueError("ef must be a positive integer.")

        if not isinstance(entry_points, list):
            raise TypeError("Entry points must be a list.")

        candidates: PriorityQueue[dict[str, Any]] = PriorityQueue(_compare_distance)
        best: PriorityQueue[dict[str, Any]] = PriorityQueue(_compare_worst_first)
        visited: set[str] = set()
        distance_fn = self.distance_function

        for entry_id in entry_points:
            if entry_id in visited:
                continue

            node = self.nodes.get(entry_id)
            if node is None:
                raise ValueError(f"Entry point {entry_id} does not exist.")
            if node.level < layer:
                raise ValueError("Entry point does not exist in requested layer.")

            visited.add(entry_id)
            candidate = {
                "id": node.id,
                "distance": distance_fn(query, node.vector),
            }
            candidates.push(candidate)
            best.push(candidate)
            if best.size > ef:
                best.pop()

        while not candidates.is_empty:
            current = candidates.pop()
            worst = best.peek()
            assert current is not None and worst is not None

            if best.size >= ef and _compare_distance(current, worst) > 0:
                break

            current_node = self.nodes[current["id"]]

            for neighbor_id in current_node.neighbors[layer]:
                if neighbor_id in visited:
                    continue
                visited.add(neighbor_id)

                neighbor = self.nodes.get(neighbor_id)
                if neighbor is None or neighbor.level < layer:
                    continue

                candidate = {
                    "id": neighbor.id,
                    "distance": distance_fn(query, neighbor.vector),
                }

                current_worst = best.peek()
                if (
                    best.size < ef
                    or current_worst is None
                    or _compare_distance(candidate, current_worst) < 0
                ):
                    candidates.push(candidate)
                    best.push(candidate)
                    if best.size > ef:
                        best.pop()

        return sorted(
            best.to_sorted_list(),
            key=lambda item: (item["distance"], item["id"]),
        )

    def _select_neighbors(
        self,
        candidates: list[dict[str, Any]],
        max_neighbors: int,
    ) -> list[dict[str, Any]]:
        return sorted(
            candidates,
            key=lambda item: (item["distance"], item["id"]),
        )[:max_neighbors]

    def _connect_nodes(self, id_a: str, id_b: str, layer: int) -> None:
        if id_a == id_b:
            return

        node_a = self.nodes.get(id_a)
        node_b = self.nodes.get(id_b)
        if node_a is None or node_b is None:
            raise ValueError("Cannot connect nodes that do not exist.")
        if node_a.level < layer or node_b.level < layer:
            raise ValueError("Both nodes must exist in the connection layer.")

        node_a.neighbors[layer].add(id_b)
        node_b.neighbors[layer].add(id_a)

    def _prune_connections(self, node: _HNSWNode, layer: int) -> None:
        max_neighbors = 2 * self.M if layer == 0 else self.M
        neighbor_ids = list(node.neighbors[layer])

        if len(neighbor_ids) <= max_neighbors:
            return

        distance_fn = self.distance_function
        ranked: list[dict[str, Any]] = []
        for nid in neighbor_ids:
            neighbor = self.nodes.get(nid)
            if neighbor is None:
                continue
            ranked.append(
                {
                    "id": nid,
                    "distance": distance_fn(node.vector, neighbor.vector),
                }
            )

        ranked.sort(key=lambda item: (item["distance"], item["id"]))
        keep = {item["id"] for item in ranked[:max_neighbors]}

        for nid in neighbor_ids:
            if nid in keep:
                continue
            node.neighbors[layer].discard(nid)
            neighbor = self.nodes.get(nid)
            if neighbor is not None:
                neighbor.neighbors[layer].discard(node.id)

    def insert(
        self,
        node_id: str,
        vector: VectorLike,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Insert a new vector node into the multilayer HNSW graph."""
        if not isinstance(node_id, str) or not node_id.strip():
            raise TypeError("Node ID must be a non-empty string.")

        if node_id in self.nodes:
            raise ValueError(f"Node ID {node_id} already exists.")

        validate_vector(vector)

        if metadata is None:
            meta: dict[str, Any] = {}
        elif isinstance(metadata, dict):
            meta = dict(metadata)
        else:
            raise TypeError("Metadata must be a dictionary.")

        arr = np.array(vector, dtype=np.float64, copy=True)

        if self.dimensions is not None and arr.shape[0] != self.dimensions:
            raise ValueError("Vector dimensions do not match index.")

        if self.metric == "cosine" and np.all(arr == 0.0):
            raise ValueError("Zero vectors cannot be inserted with cosine distance.")

        level = self._random_level()
        new_node = self._create_node(node_id, arr, meta, level)

        # Case 1: First node
        if not self.nodes:
            self.dimensions = int(arr.shape[0])
            self.nodes[node_id] = new_node
            self.entry_point = node_id
            self.max_level = level
            return node_id

        self.nodes[node_id] = new_node
        previous_max_level = self.max_level
        current_entry_point = self.entry_point
        assert current_entry_point is not None

        # Case 2: Greedy descent through upper layers
        for layer in range(previous_max_level, level, -1):
            current_entry_point, _, _ = self._greedy_search(
                arr,
                current_entry_point,
                layer,
            )

        # Case 3: Search and connect at applicable layers
        lowest_connectable = min(level, previous_max_level)
        for layer in range(lowest_connectable, -1, -1):
            candidates = self._search_layer(
                arr,
                [current_entry_point],
                self.ef_construction,
                layer,
            )

            max_neighbors = 2 * self.M if layer == 0 else self.M
            selected = self._select_neighbors(candidates, max_neighbors)

            for candidate in selected:
                self._connect_nodes(node_id, candidate["id"], layer)

            for candidate in selected:
                neighbor = self.nodes[candidate["id"]]
                self._prune_connections(neighbor, layer)

            self._prune_connections(new_node, layer)

            if candidates:
                current_entry_point = candidates[0]["id"]

        # Case 4: Update entry point if new node reaches higher level
        if level > previous_max_level:
            self.entry_point = node_id
            self.max_level = level

        return node_id

    def _navigate_to_layer_zero(self, query: np.ndarray) -> Optional[str]:
        if self.entry_point is None:
            return None

        current_id = self.entry_point
        for layer in range(self.max_level, 0, -1):
            current_id, _, _ = self._greedy_search(query, current_id, layer)

        return current_id

    def search(
        self,
        query_vector: VectorLike,
        k: int = 5,
        ef_search: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Search for the approximate nearest K vectors."""
        validate_vector(query_vector)

        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("K must be a positive integer.")

        active_ef = self.ef_search if ef_search is None else ef_search
        if isinstance(active_ef, bool) or not isinstance(active_ef, int) or active_ef <= 0:
            raise ValueError("efSearch must be a positive integer.")

        if not self.nodes:
            return []

        query = np.asarray(query_vector, dtype=np.float64)
        self._validate_query(query, 0)

        search_width = max(k, active_ef)
        entry_id = self._navigate_to_layer_zero(query)
        if entry_id is None:
            return []

        candidates = self._search_layer(query, [entry_id], search_width, 0)

        results: list[dict[str, Any]] = []
        for candidate in candidates[:k]:
            node = self.nodes[candidate["id"]]
            results.append(
                {
                    "id": candidate["id"],
                    "distance": candidate["distance"],
                    "metadata": dict(node.metadata),
                }
            )
        return results

    @property
    def size(self) -> int:
        """Return the number of nodes in the graph."""
        return len(self.nodes)

    def get_stats(self) -> dict[str, Any]:
        """Return graph topology and configuration statistics."""
        layer_distribution: dict[int, int] = {}
        total_edges = 0

        for node in self.nodes.values():
            for layer in range(node.level + 1):
                layer_distribution[layer] = layer_distribution.get(layer, 0) + 1
                total_edges += len(node.neighbors[layer])

        return {
            "totalNodes": len(self.nodes),
            "dimensions": self.dimensions,
            "maxLevel": self.max_level,
            "entryPoint": self.entry_point,
            "totalDirectedEdges": total_edges,
            "layerDistribution": layer_distribution,
            "metric": self.metric,
            "M": self.M,
            "efConstruction": self.ef_construction,
            "efSearch": self.ef_search,
        }
