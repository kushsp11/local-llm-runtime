#!/usr/bin/env python3
"""Benchmark random-access tensor reads and RAM-cache behavior.

This is intentionally independent of any LLM framework. It measures the storage
primitive we will later use for model tensors.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path

from llmrt.memory.manager import MemoryManager
from llmrt.storage.manifest import TensorRecord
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
            name=f"tensor_{i:06d}",
            offset=i * tensor_bytes,
            nbytes=tensor_bytes,
            dtype="bytes",
            shape=(tensor_bytes,),
            layer=i,
        )
        for i in range(tensor_count)
    ]


def run(args: argparse.Namespace) -> dict:
    records = create_fixture(args.file, args.tensors, args.tensor_bytes)
    with TensorStore(args.file) as store:
        manager = MemoryManager(store, args.cache_bytes)
        rng = random.Random(args.seed)
        order = list(range(args.tensors))
        if args.pattern == "random":
            rng.shuffle(order)
        elif args.pattern == "sequential":
            pass
        elif args.pattern == "strided":
            order = order[:: args.stride]

        latencies = []
        started = time.perf_counter()
        for i in order * args.passes:
            t0 = time.perf_counter_ns()
            manager.get(records[i])
            latencies.append((time.perf_counter_ns() - t0) / 1e6)
        elapsed = time.perf_counter() - started

    result = {
        "file": str(args.file),
        "pattern": args.pattern,
        "tensors": len(records),
        "tensor_bytes": args.tensor_bytes,
        "cache_bytes": args.cache_bytes,
        "passes": args.passes,
        "operations": len(latencies),
        "elapsed_seconds": elapsed,
        "throughput_gb_s": (len(latencies) * args.tensor_bytes) / elapsed / 1e9,
        "latency_ms_avg": statistics.mean(latencies),
        "latency_ms_p50": statistics.median(latencies),
        "latency_ms_p95": sorted(latencies)[int(len(latencies) * 0.95) - 1],
        "stats": manager.stats,
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, default=Path("benchmarks/data/model.bin"))
    p.add_argument("--tensors", type=int, default=128)
    p.add_argument("--tensor-bytes", type=int, default=1024 * 1024)
    p.add_argument("--cache-bytes", type=int, default=32 * 1024 * 1024)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--pattern", choices=["sequential", "random", "strided"], default="sequential")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    run(p.parse_args())


if __name__ == "__main__":
    main()
