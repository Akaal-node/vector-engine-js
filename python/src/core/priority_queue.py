"""Custom binary heap priority queue used by the HNSW search algorithm."""

from __future__ import annotations

from functools import cmp_to_key
from typing import Callable, Generic, Optional, TypeVar

T = TypeVar("T")


class PriorityQueue(Generic[T]):
    """Generic binary heap driven by a JavaScript-style comparator function.

    The comparator ``compare(a, b)`` should return:
    - a negative number if ``a`` has higher priority than ``b`` (comes out first),
    - ``0`` if they have equal priority,
    - a positive number if ``b`` has higher priority than ``a``.
    """

    def __init__(self, compare: Callable[[T, T], int | float]) -> None:
        if not callable(compare):
            raise TypeError("A comparison function is required.")
        self._heap: list[T] = []
        self._compare = compare

    @property
    def size(self) -> int:
        """Return the number of items currently in the heap."""
        return len(self._heap)

    @property
    def is_empty(self) -> bool:
        """Return True if the heap contains no items."""
        return len(self._heap) == 0

    def peek(self) -> Optional[T]:
        """Return the highest-priority item without removing it, or None."""
        return self._heap[0] if self._heap else None

    def push(self, value: T) -> None:
        """Insert a value into the heap while maintaining heap order."""
        self._heap.append(value)
        self._bubble_up(len(self._heap) - 1)

    def pop(self) -> Optional[T]:
        """Remove and return the highest-priority item, or None if empty."""
        if not self._heap:
            return None

        top = self._heap[0]
        last = self._heap.pop()

        if self._heap:
            self._heap[0] = last
            self._bubble_down(0)

        return top

    def _bubble_up(self, index: int) -> None:
        heap = self._heap
        compare = self._compare

        while index > 0:
            parent = (index - 1) // 2
            if compare(heap[index], heap[parent]) >= 0:
                break
            heap[index], heap[parent] = heap[parent], heap[index]
            index = parent

    def _bubble_down(self, index: int) -> None:
        heap = self._heap
        compare = self._compare
        length = len(heap)

        while True:
            left = 2 * index + 1
            right = 2 * index + 2
            best = index

            if left < length and compare(heap[left], heap[best]) < 0:
                best = left

            if right < length and compare(heap[right], heap[best]) < 0:
                best = right

            if best == index:
                break

            heap[index], heap[best] = heap[best], heap[index]
            index = best

    def to_sorted_list(self) -> list[T]:
        """Return a sorted copy of the heap items without mutating the heap."""
        return sorted(self._heap, key=cmp_to_key(self._compare))
