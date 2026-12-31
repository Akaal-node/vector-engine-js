"""Vector validation, inner products, norms, and distance metrics.

Supports Euclidean, Manhattan, and Cosine distances using NumPy for
numerical operations while preserving strict input validation matching
the original JavaScript implementation.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence, Union

import numpy as np

VectorLike = Union[Sequence[float], np.ndarray]
DistanceFunction = Callable[[VectorLike, VectorLike], float]


def validate_vector(vector: VectorLike, name: str = "vector") -> None:
    """Validate that a vector is a non-empty 1D sequence of finite numbers.

    Args:
        vector: Input vector as a list, tuple, or 1D NumPy array.
        name: Label used in error messages.

    Raises:
        TypeError: If input is not a sequence/array or contains non-finite /
            non-numeric values (including booleans).
        ValueError: If the vector is empty or not 1-dimensional.
    """
    if isinstance(vector, np.ndarray):
        if vector.ndim != 1:
            raise ValueError(f"{name} must be a 1-dimensional vector.")
        if vector.size == 0:
            raise ValueError(f"{name} cannot be empty.")
        if vector.dtype == np.bool_ or not np.issubdtype(vector.dtype, np.number):
            raise TypeError(f"{name} must contain only finite numbers.")
        if not np.all(np.isfinite(vector)):
            raise TypeError(f"{name} must contain only finite numbers.")
        return

    if not isinstance(vector, (list, tuple)):
        raise TypeError(f"{name} must be a list, tuple, or 1D numpy array.")

    if len(vector) == 0:
        raise ValueError(f"{name} cannot be empty.")

    for index, value in enumerate(vector):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"{name}[{index}] must be a finite number.")
        if not math.isfinite(float(value)):
            raise TypeError(f"{name}[{index}] must be a finite number.")


def validate_pair(a: VectorLike, b: VectorLike) -> tuple[np.ndarray, np.ndarray]:
    """Validate two vectors and ensure they share the same dimensionality."""
    validate_vector(a, "Vector A")
    validate_vector(b, "Vector B")

    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)

    if arr_a.shape[0] != arr_b.shape[0]:
        raise ValueError("Vectors must have the same number of dimensions.")

    return arr_a, arr_b


def to_float_array(vector: VectorLike, name: str = "vector") -> np.ndarray:
    """Validate and convert a vector into a float64 NumPy array copy."""
    validate_vector(vector, name)
    return np.array(vector, dtype=np.float64, copy=True)


def dot_product(a: VectorLike, b: VectorLike) -> float:
    """Compute the dot product of two vectors."""
    arr_a, arr_b = validate_pair(a, b)
    return float(np.dot(arr_a, arr_b))


def magnitude(vector: VectorLike) -> float:
    """Compute the Euclidean (L2) norm of a vector."""
    validate_vector(vector)
    arr = np.asarray(vector, dtype=np.float64)
    return float(np.sqrt(np.dot(arr, arr)))


def euclidean_distance(a: VectorLike, b: VectorLike) -> float:
    """Compute Euclidean (L2) distance between two vectors."""
    arr_a, arr_b = validate_pair(a, b)
    diff = arr_a - arr_b
    return float(np.sqrt(np.dot(diff, diff)))


def manhattan_distance(a: VectorLike, b: VectorLike) -> float:
    """Compute Manhattan (L1) distance between two vectors."""
    arr_a, arr_b = validate_pair(a, b)
    return float(np.sum(np.abs(arr_a - arr_b)))


def cosine_similarity(a: VectorLike, b: VectorLike) -> float:
    """Compute cosine similarity clamped to [-1.0, 1.0].

    Raises:
        ValueError: If either vector has zero magnitude.
    """
    arr_a, arr_b = validate_pair(a, b)

    mag_a = float(np.sqrt(np.dot(arr_a, arr_a)))
    mag_b = float(np.sqrt(np.dot(arr_b, arr_b)))
    denominator = mag_a * mag_b

    if denominator == 0.0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")

    similarity = float(np.dot(arr_a, arr_b)) / denominator
    return max(-1.0, min(1.0, similarity))


def cosine_distance(a: VectorLike, b: VectorLike) -> float:
    """Compute cosine distance (1 - cosine_similarity)."""
    return 1.0 - cosine_similarity(a, b)


DISTANCE_METRICS: dict[str, DistanceFunction] = {
    "euclidean": euclidean_distance,
    "manhattan": manhattan_distance,
    "cosine": cosine_distance,
}
