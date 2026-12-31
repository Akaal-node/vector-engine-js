"""Tests for the custom binary heap PriorityQueue."""

from src.core.priority_queue import PriorityQueue


def test_min_heap_returns_smallest_first():
    queue = PriorityQueue(lambda a, b: a - b)
    for value in [8, 3, 6, 1, 5]:
        queue.push(value)

    assert queue.pop() == 1
    assert queue.pop() == 3
    assert queue.pop() == 5


def test_max_heap_returns_largest_first():
    queue = PriorityQueue(lambda a, b: b - a)
    for value in [8, 3, 6, 1, 5]:
        queue.push(value)

    assert queue.pop() == 8
    assert queue.pop() == 6
    assert queue.pop() == 5


def test_peek_does_not_remove():
    queue = PriorityQueue(lambda a, b: a - b)
    queue.push(5)
    queue.push(2)

    assert queue.peek() == 2
    assert queue.size == 2


def test_empty_queue_returns_none():
    queue = PriorityQueue(lambda a, b: a - b)
    assert queue.is_empty is True
    assert queue.pop() is None
    assert queue.peek() is None


def test_to_sorted_list_preserves_queue():
    queue = PriorityQueue(lambda a, b: a - b)
    for value in [5, 1, 4]:
        queue.push(value)

    assert queue.to_sorted_list() == [1, 4, 5]
    assert queue.size == 3
