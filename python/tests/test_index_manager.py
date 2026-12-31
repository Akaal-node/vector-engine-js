"""Tests for VectorIndexManager operations and JSON persistence."""

import pytest

from src.core.index_manager import VectorIndexManager

ALGORITHMS = ["bruteForce", "kdTree", "hnsw"]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_insert_search_update_delete(algorithm):
    manager = VectorIndexManager(
        algorithm=algorithm,
        options={"metric": "euclidean", "M": 8, "efConstruction": 100, "efSearch": 50, "random": lambda: 0.5},
    )
    manager.insert("A", [0, 0], {"label": "Origin"})
    manager.insert("B", [5, 5], {"label": "Far"})
    assert manager.size == 2

    manager.update("A", [4.9, 4.9], {"label": "Updated"})
    res = manager.search([4.9, 4.9], 1)
    assert res[0]["id"] == "A"
    assert res[0]["metadata"]["label"] == "Updated"

    assert manager.delete("B") is True
    assert manager.delete("Missing") is False
    assert manager.size == 1


def test_delete_document_and_document_listing():
    manager = VectorIndexManager(algorithm="bruteForce", options={"metric": "euclidean"})
    manager.insert("d1-1", [1, 0], {"documentId": "d1", "source": "a.pdf", "totalChunks": 2})
    manager.insert("d1-2", [2, 0], {"documentId": "d1", "source": "a.pdf", "totalChunks": 2})
    manager.insert("d2-1", [3, 0], {"documentId": "d2", "source": "b.pdf", "totalChunks": 1})

    assert manager.has_document("d1") is True
    assert len(manager.get_documents()) == 2

    removed = manager.delete_document("d1")
    assert removed == 2
    assert manager.has_document("d1") is False
    assert manager.size == 1


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_save_and_restore(tmp_path, algorithm):
    file_path = tmp_path / "vectors.json"
    options = {"metric": "euclidean", "M": 8, "efConstruction": 100, "efSearch": 50}

    original = VectorIndexManager(algorithm=algorithm, options=options)
    original.insert("A", [0, 0], {"label": "Origin"})
    original.insert("B", [5, 5], {"label": "Far"})
    original.update("B", [1, 1], {"label": "Updated"})
    original.delete("A")
    original.save(file_path)

    restored = VectorIndexManager(algorithm=algorithm, options=options)
    count = restored.load(file_path)
    assert count == 1
    assert restored.size == 1

    results = restored.search([1, 1], 1)
    assert results[0]["id"] == "B"
    assert results[0]["metadata"]["label"] == "Updated"


def test_reject_invalid_algorithm_and_options():
    with pytest.raises(ValueError, match="Unsupported index algorithm"):
        VectorIndexManager(algorithm="invalid")

    with pytest.raises(TypeError, match="dictionary"):
        VectorIndexManager(algorithm="bruteForce", options=[])


def test_reject_update_missing_id():
    manager = VectorIndexManager(algorithm="bruteForce")
    with pytest.raises(ValueError, match="does not exist"):
        manager.update("Missing", [1, 2])
