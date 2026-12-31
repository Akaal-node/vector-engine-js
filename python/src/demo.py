"""Quick comparison demo of HNSW vs Brute Force (Python port of JS src/index.js)."""

from __future__ import annotations

import json

from src.core.brute_force import BruteForceIndex
from src.core.hnsw import HNSWIndex


def main() -> None:
    vectors = [
        {"id": "A", "vector": [0, 0]},
        {"id": "B", "vector": [5, 0]},
        {"id": "C", "vector": [2, 0]},
        {"id": "D", "vector": [1, 0]},
        {"id": "E", "vector": [3, 1]},
    ]

    hnsw = HNSWIndex(
        metric="euclidean",
        M=8,
        ef_construction=30,
        ef_search=20,
        random=lambda: 0.5,
    )
    brute = BruteForceIndex(metric="euclidean")

    for item in vectors:
        hnsw.insert(item["id"], item["vector"], {"label": item["id"]})
        brute.insert(item["id"], item["vector"], {"label": item["id"]})

    query = [1.1, 0]
    k = 3

    print("\n===== HNSW SEARCH =====")
    hnsw_results = hnsw.search(query, k)
    for idx, result in enumerate(hnsw_results, start=1):
        print(f"{idx}. {result['id']}: {result['distance']:.4f}")

    print("\n===== BRUTE FORCE SEARCH =====")
    brute_results = brute.search(query, k)
    for idx, result in enumerate(brute_results, start=1):
        print(f"{idx}. {result['id']}: {result['distance']:.4f}")

    print("\n===== GRAPH STATISTICS =====")
    print(json.dumps(hnsw.get_stats(), indent=2))

    print("\n===== SEARCH COMPARISON =====")
    print("HNSW results:", [r["id"] for r in hnsw_results])
    print("Brute Force results:", [r["id"] for r in brute_results])
    print("\n================================")


if __name__ == "__main__":
    main()
