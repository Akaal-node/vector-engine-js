"""Tests for HNSWIndex graph construction, search, validation, and recall."""

import random
import pytest

from src.core.brute_force import BruteForceIndex
from src.core.hnsw import HNSWIndex


def test_empty_and_single_node():
    hnsw = HNSWIndex(metric="euclidean", random=lambda: 0.5)
    assert hnsw.search([1, 0], 3) == []

    hnsw.insert("A", [1, 0], {"label": "only"})
    assert hnsw.size == 1
    results = hnsw.search([1, 0], 3)
    assert len(results) == 1
    assert results[0]["id"] == "A"
    assert results[0]["metadata"]["label"] == "only"


def test_duplicate_id_rejected():
    hnsw = HNSWIndex(metric="euclidean", random=lambda: 0.5)
    hnsw.insert("A", [1, 0])
    with pytest.raises(ValueError, match="already exists"):
        hnsw.insert("A", [2, 0])


def test_dimension_mismatch_and_zero_cosine():
    hnsw = HNSWIndex(metric="cosine", random=lambda: 0.5)
    with pytest.raises(ValueError, match="Zero vectors"):
        hnsw.insert("Z", [0, 0])

    hnsw.insert("A", [1, 0])
    with pytest.raises(ValueError, match="dimensions"):
        hnsw.insert("B", [1, 0, 0])


def test_multilayer_graph_stats_and_degree_limits():
    rng = random.Random(42)
    hnsw = HNSWIndex(
        metric="euclidean",
        M=4,
        ef_construction=40,
        ef_search=20,
        random=rng.random,
    )
    for i in range(60):
        hnsw.insert(f"N{i}", [rng.uniform(-10, 10), rng.uniform(-10, 10)])

    stats = hnsw.get_stats()
    assert stats["totalNodes"] == 60
    assert stats["maxLevel"] >= 0
    assert stats["totalDirectedEdges"] > 0

    for node in hnsw.nodes.values():
        for layer in range(node.level + 1):
            limit = 2 * hnsw.M if layer == 0 else hnsw.M
            assert len(node.neighbors[layer]) <= limit


def test_hnsw_high_recall_against_brute_force():
    rng = random.Random(12345)
    dims = 16
    n_vectors = 200
    k = 10

    hnsw = HNSWIndex(
        metric="euclidean",
        M=12,
        ef_construction=100,
        ef_search=64,
        random=random.Random(99).random,
    )
    brute = BruteForceIndex(metric="euclidean")

    for i in range(n_vectors):
        vec = [rng.uniform(-1, 1) for _ in range(dims)]
        hnsw.insert(f"V{i}", vec)
        brute.insert(f"V{i}", vec)

    total_recall = 0.0
    queries = 20
    for _ in range(queries):
        query = [rng.uniform(-1, 1) for _ in range(dims)]
        exact_ids = {r["id"] for r in brute.search(query, k)}
        approx_ids = {r["id"] for r in hnsw.search(query, k)}
        total_recall += len(exact_ids & approx_ids) / k

    avg_recall = total_recall / queries
    assert avg_recall >= 0.90, f"Expected high recall >= 0.90, got {avg_recall:.3f}"
