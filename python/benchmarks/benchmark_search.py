"""Benchmark comparing Brute Force, KD-Tree, and HNSW on identical datasets.

Measures:
- Index construction time (ms)
- Single-vector insertion time (average us/insert)
- Search latency (average and P95 in ms)
- Peak memory allocation during build (KB via tracemalloc)
- Exact match / Recall@K against Brute Force ground truth

Saves actual measurements to JSON and CSV under ``benchmarks/results/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.brute_force import BruteForceIndex  # noqa: E402
from src.core.hnsw import HNSWIndex  # noqa: E402
from src.core.kd_tree import KDTreeIndex  # noqa: E402


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, int(np.ceil(p * len(ordered))) - 1)
    return ordered[idx]


def _recall_at_k(exact: list[dict[str, Any]], predicted: list[dict[str, Any]]) -> float:
    if not exact:
        return 0.0
    exact_ids = {item["id"] for item in exact}
    hits = sum(1 for item in predicted if item["id"] in exact_ids)
    return hits / len(exact)


def _generate_dataset(count: int, dims: int, seed: int) -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    matrix = rng.uniform(-1.0, 1.0, size=(count, dims)).astype(np.float64)
    return [(f"V{i}", matrix[i]) for i in range(count)]


def _generate_queries(count: int, dims: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    matrix = rng.uniform(-1.0, 1.0, size=(count, dims)).astype(np.float64)
    return [matrix[i] for i in range(count)]


def _benchmark_size(
    size: int,
    dims: int,
    query_count: int,
    k: int,
    ef_values: list[int],
    include_kdtree: bool,
) -> list[dict[str, Any]]:
    print(f"\n===== DATASET: {size} vectors | {dims}D | {query_count} queries | K={k} =====")
    vectors = _generate_dataset(size, dims, seed=12345)
    queries = _generate_queries(query_count, dims, seed=98765)
    rows: list[dict[str, Any]] = []

    # 1. Brute Force (Exact baseline)
    tracemalloc.start()
    t0 = time.perf_counter()
    brute = BruteForceIndex(metric="euclidean")
    for vid, vec in vectors:
        brute.insert(vid, vec)
    bf_build_ms = (time.perf_counter() - t0) * 1000.0
    _, bf_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    exact_results = [brute.search(q, k) for q in queries]
    bf_latencies: list[float] = []
    for q in queries:
        t0 = time.perf_counter()
        brute.search(q, k)
        bf_latencies.append((time.perf_counter() - t0) * 1000.0)

    bf_avg = statistics.mean(bf_latencies)
    bf_p95 = _percentile(bf_latencies, 0.95)
    print(f"[Brute Force] build={bf_build_ms:.2f} ms | avg={bf_avg:.4f} ms | p95={bf_p95:.4f} ms | mem={bf_peak_bytes/1024:.1f} KB")
    rows.append(
        {
            "dataset_size": size,
            "dimensions": dims,
            "metric": "euclidean",
            "algorithm": "bruteForce",
            "ef_search": "",
            "build_time_ms": round(bf_build_ms, 3),
            "avg_insert_us": round((bf_build_ms * 1000.0) / size, 3),
            "avg_search_ms": round(bf_avg, 4),
            "p95_search_ms": round(bf_p95, 4),
            "speedup_vs_bf": 1.0,
            "recall_at_k": 1.0,
            "peak_memory_kb": round(bf_peak_bytes / 1024.0, 2),
        }
    )

    # 2. KD-Tree (batch build via record load + rebuild to reflect realistic construction cost)
    if include_kdtree:
        from src.core.kd_tree import _KDRecord  # noqa: PLC0415

        tracemalloc.start()
        t0 = time.perf_counter()
        kd = KDTreeIndex(metric="euclidean")
        kd.dimensions = dims
        kd._records = {
            vid: _KDRecord(id=vid, vector=vec.copy(), metadata={})
            for vid, vec in vectors
        }
        kd.rebuild()
        kd_build_ms = (time.perf_counter() - t0) * 1000.0
        _, kd_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        kd_latencies: list[float] = []
        kd_recalls: list[float] = []
        for i, q in enumerate(queries):
            t0 = time.perf_counter()
            res = kd.search(q, k)
            kd_latencies.append((time.perf_counter() - t0) * 1000.0)
            kd_recalls.append(_recall_at_k(exact_results[i], res))

        kd_avg = statistics.mean(kd_latencies)
        kd_p95 = _percentile(kd_latencies, 0.95)
        kd_recall = statistics.mean(kd_recalls)
        print(
            f"[KD-Tree]     build={kd_build_ms:.2f} ms | avg={kd_avg:.4f} ms | "
            f"p95={kd_p95:.4f} ms | recall={kd_recall*100:.2f}% | mem={kd_peak_bytes/1024:.1f} KB"
        )
        rows.append(
            {
                "dataset_size": size,
                "dimensions": dims,
                "metric": "euclidean",
                "algorithm": "kdTree",
                "ef_search": "",
                "build_time_ms": round(kd_build_ms, 3),
                "avg_insert_us": round((kd_build_ms * 1000.0) / size, 3),
                "avg_search_ms": round(kd_avg, 4),
                "p95_search_ms": round(kd_p95, 4),
                "speedup_vs_bf": round(bf_avg / kd_avg, 3) if kd_avg > 0 else 0.0,
                "recall_at_k": round(kd_recall, 4),
                "peak_memory_kb": round(kd_peak_bytes / 1024.0, 2),
            }
        )

    # 3. HNSW
    tracemalloc.start()
    t0 = time.perf_counter()
    hnsw = HNSWIndex(
        metric="euclidean",
        M=16,
        ef_construction=100,
        ef_search=max(ef_values),
        random=random.Random(45678).random,
    )
    for vid, vec in vectors:
        hnsw.insert(vid, vec)
    hnsw_build_ms = (time.perf_counter() - t0) * 1000.0
    _, hnsw_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Warm-up
    for q in queries[: min(5, len(queries))]:
        hnsw.search(q, k, ef_search=ef_values[0])

    for ef in ef_values:
        latencies: list[float] = []
        recalls: list[float] = []
        for i, q in enumerate(queries):
            t0 = time.perf_counter()
            res = hnsw.search(q, k, ef_search=ef)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            recalls.append(_recall_at_k(exact_results[i], res))

        avg_ms = statistics.mean(latencies)
        p95_ms = _percentile(latencies, 0.95)
        avg_recall = statistics.mean(recalls)
        speedup = bf_avg / avg_ms if avg_ms > 0 else 0.0
        print(
            f"[HNSW ef={ef:<3}] build={hnsw_build_ms:.2f} ms | avg={avg_ms:.4f} ms | "
            f"p95={p95_ms:.4f} ms | recall={avg_recall*100:.2f}% | speedup={speedup:.2f}x | "
            f"mem={hnsw_peak_bytes/1024:.1f} KB"
        )
        rows.append(
            {
                "dataset_size": size,
                "dimensions": dims,
                "metric": "euclidean",
                "algorithm": "hnsw",
                "ef_search": ef,
                "build_time_ms": round(hnsw_build_ms, 3),
                "avg_insert_us": round((hnsw_build_ms * 1000.0) / size, 3),
                "avg_search_ms": round(avg_ms, 4),
                "p95_search_ms": round(p95_ms, 4),
                "speedup_vs_bf": round(speedup, 3),
                "recall_at_k": round(avg_recall, 4),
                "peak_memory_kb": round(hnsw_peak_bytes / 1024.0, 2),
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Brute Force, KD-Tree, and HNSW.")
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000], help="Dataset sizes to benchmark.")
    parser.add_argument("--dims", type=int, default=32, help="Vector dimensionality.")
    parser.add_argument("--queries", type=int, default=30, help="Number of query vectors.")
    parser.add_argument("--k", type=int, default=10, help="Top-K neighbors to retrieve.")
    parser.add_argument("--ef", nargs="+", type=int, default=[50, 100, 150], help="HNSW efSearch values.")
    parser.add_argument("--skip-kdtree", action="store_true", help="Skip KD-Tree benchmarks.")
    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []
    for size in args.sizes:
        all_rows.extend(
            _benchmark_size(
                size=size,
                dims=args.dims,
                query_count=args.queries,
                k=args.k,
                ef_values=args.ef,
                include_kdtree=not args.skip_kdtree,
            )
        )

    results_dir = PROJECT_ROOT / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    json_path = results_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    csv_path = results_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSaved benchmark results to:\n  {json_path}\n  {csv_path}")


if __name__ == "__main__":
    main()
