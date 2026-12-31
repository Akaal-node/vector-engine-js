"""Tests for BruteForceIndex."""

import pytest

from src.core.brute_force import BruteForceIndex


def test_insert_and_count():
    index = BruteForceIndex(metric="euclidean")
    index.insert("A", [1, 0])
    index.insert("B", [0, 1])
    assert index.size == 2


def test_empty_index_search():
    index = BruteForceIndex(metric="euclidean")
    assert index.search([1, 0], 3) == []


def test_single_vector_index():
    index = BruteForceIndex(metric="euclidean")
    index.insert("A", [1, 0])
    results = index.search([1, 0], 5)
    assert len(results) == 1
    assert results[0]["id"] == "A"
    assert results[0]["distance"] == 0.0


def test_duplicate_vectors_deterministic():
    index = BruteForceIndex(metric="euclidean")
    index.insert("B", [1, 0])
    index.insert("A", [1, 0])
    results = index.search([1, 0], 2)
    assert [r["id"] for r in results] == ["A", "B"]
    assert results[0]["distance"] == results[1]["distance"] == 0.0


def test_find_nearest_and_top_k():
    index = BruteForceIndex(metric="euclidean")
    index.insert("A", [1, 0])
    index.insert("B", [0, 1])
    index.insert("C", [0.9, 0.1])
    index.insert("D", [-1, 0])

    results = index.search([1, 0], 2)
    assert [r["id"] for r in results] == ["A", "C"]


def test_results_sorted_by_distance():
    index = BruteForceIndex(metric="euclidean")
    index.insert("A", [5, 5])
    index.insert("B", [1, 1])
    index.insert("C", [2, 2])

    results = index.search([0, 0], 3)
    assert results[0]["distance"] < results[1]["distance"] < results[2]["distance"]


def test_cosine_and_manhattan_metrics():
    cos_index = BruteForceIndex(metric="cosine")
    cos_index.insert("A", [1, 0])
    cos_index.insert("B", [0, 1])
    res = cos_index.search([1, 0], 1)
    assert res[0]["id"] == "A"
    assert res[0]["distance"] == 0.0

    man_index = BruteForceIndex(metric="manhattan")
    man_index.insert("A", [1, 2])
    man_index.insert("B", [4, 6])
    assert man_index.search([1, 2], 1)[0]["distance"] == 0.0
    assert man_index.search([4, 6], 2)[1]["distance"] == 7.0


def test_metadata_preservation():
    index = BruteForceIndex(metric="euclidean")
    index.insert("A", [1, 0], {"text": "Binary Search Tree", "page": 30})
    results = index.search([1, 0], 1)
    assert results[0]["metadata"]["text"] == "Binary Search Tree"
    assert results[0]["metadata"]["page"] == 30


def test_update_and_delete():
    index = BruteForceIndex(metric="euclidean")
    index.insert("A", [1, 0])
    index.insert("A", [5, 5])
    assert index.size == 1
    assert index.search([5, 5], 1)[0]["id"] == "A"

    assert index.delete("A") is True
    assert index.delete("A") is False
    assert index.size == 0


def test_reject_invalid_dimensions_and_k():
    index = BruteForceIndex(metric="euclidean")
    index.insert("A", [1, 0])

    with pytest.raises(ValueError, match="dimensions"):
        index.insert("B", [1, 2, 3])

    with pytest.raises(ValueError, match="positive integer"):
        index.search([1, 0], 0)


def test_reject_zero_vector_with_cosine():
    index = BruteForceIndex(metric="cosine")
    with pytest.raises(ValueError, match="Zero vectors"):
        index.insert("Z", [0, 0])
