#!/usr/bin/env python3
"""Rigorous benchmark comparing baseline demand paging vs predictive prefetch vs warm OS cache.

Evaluates:
- Test A: Cold demand paging (each scenario or pass avoids cache reuse)
- Test B: Predictive prefetching concurrent with simulated computation
- Test C: Prefetch disabled with warm filesystem cache
- Controlled synthetic I/O latency mode (--io-delay-ms)
- Parameter sweeps over compute times and prefetch windows
- Full telemetry: useful, waited, too_late, unused, SSD reads, RAM hits
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

from llmrt.memory.cache import ByteLRUCache
from llmrt.memory.manager import MemoryManager
from llmrt.prefetch.engine import PrefetchEngine
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.storage.manifest import ModelManifest, TensorRecord
from llmrt.storage.tensor_store import TensorStore


def create_fixture(path: Path, tensor_count: int, tensor_bytes: int) -> list[TensorRecord]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size != tensor_count * tensor_bytes:
        with path.open("wb") as f:
            chunk = os.urandom(min(tensor_bytes, 4 * 1024 * 1024))
            for _ in range(tensor_count):
                remaining = tensor_bytes
                while remaining:
                    n = min(remaining, len(chunk))
                    f.write(chunk[:n])
                    remaining -= n

    return [
        TensorRecord(
            name=f"layer_{i:04d}",
            offset=i * tensor_bytes,
            nbytes=tensor_bytes,
            dtype="bytes",
            shape=(tensor_bytes,),
            layer=i,
        )
        for i in range(tensor_count)
    ]


def simulate_compute(duration_ms: float) -> None:
    """Simulate computation time using sleep."""
    if duration_ms <= 0:
        return
    time.sleep(duration_ms / 1000.0)


def run_scenario(
    scenario_name: str,
    records: list[TensorRecord],
    file_path: Path,
    cache_bytes: int,
    passes: int,
    compute_ms: float,
    io_delay_ms: float = 0.0,
    prefetch_window: int = 0,
    workers: int = 4,
    direct_io: bool = False,
) -> dict[str, Any]:
    manifest = ModelManifest(name=f"model_{scenario_name}", source=str(file_path), tensors=records)
    latencies_ms: list[float] = []

    use_prefetch = (prefetch_window > 0)
    with AsyncTensorStore(
        file_path,
        manifest=manifest,
        max_workers=workers,
        io_delay_ms=io_delay_ms,
        direct_io=direct_io,
    ) as store:
        cache = ByteLRUCache(cache_bytes)
        prefetch_engine = None
        if use_prefetch:
            prefetch_engine = PrefetchEngine(
                store=store,
                cache=cache,
                max_queue_size=max(32, prefetch_window * 4),
                max_workers=workers,
            )

        manager = MemoryManager(
            store=store,
            ram_budget_bytes=cache_bytes,
            prefetch_engine=prefetch_engine,
            manifest=manifest,
        )
        manager.ram = cache

        start_time = time.perf_counter()
        n_tensors = len(records)

        for _ in range(passes):
            for i, record in enumerate(records):
                if use_prefetch and prefetch_engine is not None:
                    future_keys = [
                        records[j].name
                        for j in range(i + 1, min(i + 1 + prefetch_window, n_tensors))
                    ]
                    if future_keys:
                        prefetch_engine.prefetch_many(future_keys)

                t0 = time.perf_counter_ns()
                data = manager.get(record)
                latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)

                simulate_compute(compute_ms)

        if use_prefetch and prefetch_engine is not None:
            prefetch_engine.wait_all()
            prefetch_engine.shutdown()

        elapsed_seconds = time.perf_counter() - start_time

    avg_lat = statistics.mean(latencies_ms) if latencies_ms else 0.0
    p50_lat = statistics.median(latencies_ms) if latencies_ms else 0.0
    p95_lat = (
        sorted(latencies_ms)[max(0, int(len(latencies_ms) * 0.95) - 1)]
        if latencies_ms
        else 0.0
    )

    m_stats = manager.stats
    pf_stats = prefetch_engine.stats() if prefetch_engine is not None else {
        "requests": 0,
        "submitted": 0,
        "completed": 0,
        "consumed": 0,
        "unused": 0,
        "waited": 0,
        "too_late": 0,
    }

    # Count useful vs waited from access log
    useful_count = sum(1 for e in manager.access_log if e.get("status") == "prefetch_useful")
    too_late_count = sum(1 for e in manager.access_log if e.get("status") == "prefetch_too_late")

    return {
        "scenario": scenario_name,
        "compute_ms": compute_ms,
        "io_delay_ms": io_delay_ms,
        "prefetch_window": prefetch_window,
        "elapsed_seconds": elapsed_seconds,
        "avg_consumer_latency_ms": avg_lat,
        "p50_consumer_latency_ms": p50_lat,
        "p95_consumer_latency_ms": p95_lat,
        "ssd_reads": m_stats["ssd_reads"],
        "bytes_read": m_stats["bytes_read"],
        "prefetch_submitted": pf_stats["submitted"],
        "prefetch_completed": pf_stats["completed"],
        "prefetch_consumed": pf_stats["consumed"],
        "prefetch_unused": pf_stats["unused"],
        "prefetch_waited": m_stats["prefetch_waits"],
        "prefetch_too_late": too_late_count,
        "prefetch_useful": useful_count,
        "ram_cache_hits": m_stats["cache_hits"],
    }


def run_sweeps(args: argparse.Namespace) -> list[dict[str, Any]]:
    tensor_bytes = int(args.tensor_size_mb * 1024 * 1024)
    cache_bytes = int(args.cache_size_mb * 1024 * 1024)
    records = create_fixture(args.file, args.tensors, tensor_bytes)

    matrix: list[dict[str, Any]] = []

    compute_points = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    window_points = [1, 2, 4, 8, 16]
    delay_points = [0.0, 0.5, 1.0, 2.0, 5.0]

    # 1. Compute time sweep (with default window=4, io_delay_ms=args.io_delay_ms)
    print("\n--- Running Compute Sweep (window=4) ---")
    for c_ms in compute_points:
        # Baseline (no prefetch)
        base = run_scenario(
            scenario_name=f"baseline_compute_{c_ms}ms",
            records=records,
            file_path=args.file,
            cache_bytes=cache_bytes,
            passes=args.passes,
            compute_ms=c_ms,
            io_delay_ms=args.io_delay_ms,
            prefetch_window=0,
            workers=args.workers,
        )
        # Prefetch (window=4)
        pref = run_scenario(
            scenario_name=f"prefetch_compute_{c_ms}ms",
            records=records,
            file_path=args.file,
            cache_bytes=cache_bytes,
            passes=args.passes,
            compute_ms=c_ms,
            io_delay_ms=args.io_delay_ms,
            prefetch_window=4,
            workers=args.workers,
        )
        matrix.extend([base, pref])

    # 2. Prefetch window sweep (with compute_ms=2.0, io_delay_ms=args.io_delay_ms)
    print("\n--- Running Window Sweep (compute=2.0ms) ---")
    for w in window_points:
        res = run_scenario(
            scenario_name=f"prefetch_window_{w}",
            records=records,
            file_path=args.file,
            cache_bytes=cache_bytes,
            passes=args.passes,
            compute_ms=2.0,
            io_delay_ms=args.io_delay_ms,
            prefetch_window=w,
            workers=args.workers,
        )
        matrix.append(res)

    # 3. Synthetic I/O delay sweep (with compute_ms=2.0, prefetch_window=4)
    print("\n--- Running Synthetic I/O Delay Sweep ---")
    for d_ms in delay_points:
        base = run_scenario(
            scenario_name=f"baseline_delay_{d_ms}ms",
            records=records,
            file_path=args.file,
            cache_bytes=cache_bytes,
            passes=args.passes,
            compute_ms=2.0,
            io_delay_ms=d_ms,
            prefetch_window=0,
            workers=args.workers,
        )
        pref = run_scenario(
            scenario_name=f"prefetch_delay_{d_ms}ms",
            records=records,
            file_path=args.file,
            cache_bytes=cache_bytes,
            passes=args.passes,
            compute_ms=2.0,
            io_delay_ms=d_ms,
            prefetch_window=4,
            workers=args.workers,
        )
        matrix.extend([base, pref])

    return matrix


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    tensor_bytes = int(args.tensor_size_mb * 1024 * 1024)
    cache_bytes = int(args.cache_size_mb * 1024 * 1024)

    records = create_fixture(args.file, args.tensors, tensor_bytes)

    if args.matrix:
        matrix = run_sweeps(args)
        print(json.dumps(matrix, indent=2))
        return {"matrix": matrix}

    # Test A: Cold demand paging (prefetch_window=0, direct_io optionally enabled)
    test_a = run_scenario(
        scenario_name="Test A — Cold demand paging",
        records=records,
        file_path=args.file,
        cache_bytes=cache_bytes,
        passes=args.passes,
        compute_ms=args.compute_ms,
        io_delay_ms=args.io_delay_ms,
        prefetch_window=0,
        workers=args.workers,
        direct_io=args.direct_io,
    )

    # Test B: Predictive prefetching
    test_b = run_scenario(
        scenario_name="Test B — Predictive prefetch",
        records=records,
        file_path=args.file,
        cache_bytes=cache_bytes,
        passes=args.passes,
        compute_ms=args.compute_ms,
        io_delay_ms=args.io_delay_ms,
        prefetch_window=args.prefetch_window,
        workers=args.workers,
        direct_io=args.direct_io,
    )

    # Test C: Prefetch disabled with warm filesystem cache (direct_io=False)
    test_c = run_scenario(
        scenario_name="Test C — Demand paging (warm OS filesystem cache)",
        records=records,
        file_path=args.file,
        cache_bytes=cache_bytes,
        passes=args.passes,
        compute_ms=args.compute_ms,
        io_delay_ms=args.io_delay_ms,
        prefetch_window=0,
        workers=args.workers,
        direct_io=False,
    )

    # Calculate improvements between Test A and Test B
    elapsed_imp = 0.0
    if test_a["elapsed_seconds"] > 0:
        elapsed_imp = ((test_a["elapsed_seconds"] - test_b["elapsed_seconds"]) / test_a["elapsed_seconds"]) * 100.0

    latency_imp = 0.0
    if test_a["avg_consumer_latency_ms"] > 0:
        latency_imp = ((test_a["avg_consumer_latency_ms"] - test_b["avg_consumer_latency_ms"]) / test_a["avg_consumer_latency_ms"]) * 100.0

    total_ops = len(records) * args.passes
    hit_rate = (test_b["prefetch_consumed"] / total_ops * 100.0) if total_ops > 0 else 0.0

    output = {
        "test_a_cold_demand": test_a,
        "test_b_prefetch": test_b,
        "test_c_warm_os_cache": test_c,
        "comparison": {
            "elapsed_seconds_improvement_percent": round(elapsed_imp, 2),
            "latency_reduction_percent": round(latency_imp, 2),
            "prefetch_useful_rate_percent": round(hit_rate, 2),
        },
    }

    print(json.dumps(output, indent=2))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="M1 Advanced Prefetch Benchmark & Methodology Validation")
    parser.add_argument("--file", type=Path, default=Path("benchmarks/data/prefetch_model.bin"))
    parser.add_argument("--tensor-size-mb", type=float, default=4.0, help="Size of each tensor in MB")
    parser.add_argument("--tensors", type=int, default=128, help="Number of distinct tensors")
    parser.add_argument("--passes", type=int, default=2, help="Number of execution passes")
    parser.add_argument("--prefetch-window", type=int, default=4, help="Future execution window to prefetch")
    parser.add_argument("--compute-ms", type=float, default=2.0, help="Simulated compute time per layer in ms")
    parser.add_argument("--cache-size-mb", type=float, default=32.0, help="RAM cache budget in MB")
    parser.add_argument("--workers", type=int, default=4, help="Thread pool worker count")
    parser.add_argument("--io-delay-ms", type=float, default=0.0, help="Simulated storage I/O delay in ms")
    parser.add_argument("--direct-io", action="store_true", help="Bypass OS page cache where supported (F_NOCACHE on macOS)")
    parser.add_argument("--matrix", action="store_true", help="Run full benchmark parameter matrix sweep")

    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
