"""Tests for vector validation, norms, and distance metrics."""

import math
import pytest

from src.core.distance import (
    cosine_distance,
    cosine_similarity,
    dot_product,
    euclidean_distance,
    magnitude,
    manhattan_distance,
)


def test_dot_product():
    assert dot_product([1, 2, 3], [4, 5, 6]) == 32.0


def test_magnitude():
    assert math.isclose(magnitude([3, 4]), 5.0, abs_tol=1e-10)


def test_euclidean_distance():
    assert math.isclose(euclidean_distance([1, 0], [0, 1]), math.sqrt(2), abs_tol=1e-10)


def test_manhattan_distance():
    assert manhattan_distance([1, 2], [4, 6]) == 7.0


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([1, 0], [1, 0]) == 1.0
    assert cosine_similarity([1, 0], [-1, 0]) == -1.0


def test_cosine_distance():
    assert cosine_distance([1, 0], [0, 1]) == 1.0
    assert cosine_distance([1, 0], [-1, 0]) == 2.0
    assert cosine_distance([1, 0], [1, 0]) == 0.0


def test_reject_dimension_mismatch():
    with pytest.raises(ValueError, match="same number of dimensions"):
        dot_product([1, 2], [1, 2, 3])


def test_reject_zero_vector_for_cosine():
    with pytest.raises(ValueError, match="zero vectors"):
        cosine_similarity([0, 0], [1, 2])


def test_reject_empty_vector():
    with pytest.raises(ValueError, match="cannot be empty"):
        magnitude([])


def test_reject_nan_and_inf():
    with pytest.raises(TypeError, match="finite number"):
        magnitude([1, float("nan")])
    with pytest.raises(TypeError, match="finite number"):
        magnitude([1, float("inf")])


def test_reject_boolean_values():
    with pytest.raises(TypeError, match="finite number"):
        magnitude([True, 1.0])
