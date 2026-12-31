"""Tests for KDTreeIndex compared against BruteForceIndex."""

import pytest

from src.core.brute_force import BruteForceIndex
from src.core.kd_tree import KDTreeIndex

SAMPLE_VECTORS = [
    ("A", [1, 0]),
    ("B", [0, 1]),
    ("C", [0.9, 0.1]),
    ("D", [-1, 0]),
    ("E", [0.5, 0.5]),
    ("F", [2, 3]),
]


def _populate(index_cls, metric="euclidean"):
    index = index_cls(metric=metric)
    for vid, vec in SAMPLE_VECTORS:
        index.insert(vid, vec)
    return index


def test_insert_and_search():
    index = _populate(KDTreeIndex, "euclidean")
    assert index.size == 6
    assert index.search([1, 0], 1)[0]["id"] == "A"
    assert [r["id"] for r in index.search([1, 0], 2)] == ["A", "C"]


def test_matches_brute_force_euclidean():
    kd = _populate(KDTreeIndex, "euclidean")
    bf = _populate(BruteForceIndex, "euclidean")

    for query in [[1, 0], [0.2, 0.4], [3, 2], [-1, 0]]:
        assert [r["id"] for r in kd.search(query, 3)] == [
            r["id"] for r in bf.search(query, 3)
        ]


def test_matches_brute_force_manhattan():
    kd = _populate(KDTreeIndex, "manhattan")
    bf = _populate(BruteForceIndex, "manhattan")

    query = [0.5, 0.3]
    assert [r["id"] for r in kd.search(query, 3)] == [
        r["id"] for r in bf.search(query, 3)
    ]


def test_update_and_delete():
    index = _populate(KDTreeIndex, "euclidean")
    index.insert("A", [10, 10])
    assert index.size == 6
    assert index.search([10, 10], 1)[0]["id"] == "A"

    assert index.delete("A") is True
    assert index.size == 5
    assert index.search([10, 10], 1)[0]["id"] != "A"


def test_reject_cosine_metric():
    with pytest.raises(ValueError, match="does not support"):
        KDTreeIndex(metric="cosine")


def test_prunes_distant_branches():
    index = KDTreeIndex(metric="euclidean")
    for i in range(1000):
        index.insert(f"V{i}", [float(i)])

    result = index.search([0.0], 1)
    assert result[0]["id"] == "V0"
    assert index.last_search_stats["visitedNodes"] < 1000


def test_empty_and_invalid_k():
    index = KDTreeIndex()
    assert index.search([1, 2], 3) == []
    with pytest.raises(ValueError, match="positive integer"):
        index.search([1, 0], 0)
