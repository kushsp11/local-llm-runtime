#!/usr/bin/env python3
"""M2 Execution-Aware Prefetch Benchmark.

Evaluates and compares:
1. Test A: No Prefetch (Synchronous demand-paged reads)
2. Test B: Sequential Prefetch (M1-style physical storage order lookahead)
3. Test C: Execution-Aware Prefetch (M2 graph dependency-driven lookahead)

Includes:
- Synthetic 2-layer transformer workload
- Deliberately non-sequential workload (where sequential prefetching is flawed)
- Scenarios covering compute/IO delays and cache-churn constraints
- Metrics distinguishing demand I/O, prefetch I/O, useful/unused/waited prefetches, and evictions
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

from llmrt.execution.graph import ExecutionGraph
from llmrt.execution.planner import ExecutionPlanner, ExecutionPlan
from llmrt.execution.dependency_planner import TensorDependencyPlanner
from llmrt.memory.cache import ByteLRUCache
from llmrt.memory.manager import MemoryManager
from llmrt.prefetch.engine import PrefetchEngine
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.storage.manifest import ModelManifest, TensorRecord


def create_fixture_file(path: Path, records: list[TensorRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total_size = sum(r.nbytes for r in records)
    if not path.exists() or path.stat().st_size != total_size:
        with path.open("wb") as f:
            for r in records:
                f.seek(r.offset)
                chunk = os.urandom(min(r.nbytes, 1024 * 1024))
                rem = r.nbytes
                while rem > 0:
                    n = min(rem, len(chunk))
                    f.write(chunk[:n])
                    rem -= n


def build_synthetic_transformer_workload(
    num_layers: int, tensor_bytes: int
) -> tuple[ExecutionGraph, list[TensorRecord], list[str]]:
    """Build a deterministic transformer-like computation graph.

    Each layer has:
    - QKV projection (weights: qkv_w_{l})
    - Attention output (weights: attn_out_w_{l})
    - MLP intermediate (weights: mlp_up_w_{l})
    - MLP output (weights: mlp_down_w_{l})
    Plus shared embedding (embed_w) and output projection (out_proj_w).
    """
    g = ExecutionGraph(f"transformer_{num_layers}L")
    records: list[TensorRecord] = []
    tensor_order: list[str] = ["embed_w"]

    g.add_node("embedding", inputs=["embed_w"], outputs=["hidden_0"])

    prev_node = "embedding"
    for l in range(num_layers):
        qkv_w = f"qkv_w_{l}"
        attn_out_w = f"attn_out_w_{l}"
        mlp_up_w = f"mlp_up_w_{l}"
        mlp_down_w = f"mlp_down_w_{l}"

        tensor_order.extend([qkv_w, attn_out_w, mlp_up_w, mlp_down_w])

        node_qkv = f"qkv_{l}"
        node_attn = f"attn_{l}"
        node_mlp_up = f"mlp_up_{l}"
        node_mlp_down = f"mlp_down_{l}"

        g.add_node(node_qkv, inputs=[qkv_w], dependencies=[prev_node])
        g.add_node(node_attn, inputs=[attn_out_w], dependencies=[node_qkv])
        g.add_node(node_mlp_up, inputs=[mlp_up_w], dependencies=[node_attn])
        g.add_node(node_mlp_down, inputs=[mlp_down_w], dependencies=[node_mlp_up])
        prev_node = node_mlp_down

    tensor_order.append("out_proj_w")
    g.add_node("final_output", inputs=["out_proj_w"], dependencies=[prev_node])

    offset = 0
    for i, t_name in enumerate(tensor_order):
        records.append(
            TensorRecord(
                name=t_name,
                offset=offset,
                nbytes=tensor_bytes,
                dtype="bytes",
                shape=(tensor_bytes,),
                layer=i,
            )
        )
        offset += tensor_bytes

    return g, records, tensor_order


def build_deliberately_non_sequential_workload(
    tensor_bytes: int,
) -> tuple[ExecutionGraph, list[TensorRecord], list[str]]:
    """Build a graph where sequential storage order differs radically from execution order.

    Storage Order:
      [A, B, C, X1, X2, X3, D, E, F, Y1, Y2, G, H]
    Execution DAG:
      A -> D -> E -> F -> G -> H
    Notice: B, C, X1, X2, X3, Y1, Y2 are completely unneeded in the active execution path!
    A sequential prefetcher starting at A will read B, C, X1, X2... wasting cache and I/O.
    The execution-aware prefetcher will immediately prefetch D, E, F!
    """
    g = ExecutionGraph("deliberately_non_sequential")
    # Storage order with interleaved noise tensors
    storage_tensors = [
        "A", "B", "C", "X1", "X2", "X3", "D", "E", "F", "Y1", "Y2", "G", "H"
    ]
    # Execution sequence
    g.add_node("node_A", inputs=["A"])
    g.add_node("node_D", inputs=["D"], dependencies=["node_A"])
    g.add_node("node_E", inputs=["E"], dependencies=["node_D"])
    g.add_node("node_F", inputs=["F"], dependencies=["node_E"])
    g.add_node("node_G", inputs=["G"], dependencies=["node_F"])
    g.add_node("node_H", inputs=["H"], dependencies=["node_G"])

    offset = 0
    records: list[TensorRecord] = []
    for i, name in enumerate(storage_tensors):
        records.append(
            TensorRecord(
                name=name,
                offset=offset,
                nbytes=tensor_bytes,
                dtype="bytes",
                shape=(tensor_bytes,),
                layer=i,
            )
        )
        offset += tensor_bytes

    return g, records, storage_tensors


def run_execution_scenario(
    plan: ExecutionPlan,
    records: list[TensorRecord],
    file_path: Path,
    storage_order: list[str],
    strategy: str,  # "none", "sequential", "execution_aware"
    cache_bytes: int,
    compute_ms: float,
    io_delay_ms: float,
    lookahead: int,
    workers: int = 4,
    direct_io: bool = False,
    max_prefetch_bytes: int | None = None,
) -> dict[str, Any]:
    manifest = ModelManifest(name="bench_model", source=str(file_path), tensors=records)
    latencies_ms: list[float] = []

    use_prefetch = strategy != "none"
    with AsyncTensorStore(
        file_path,
        manifest=manifest,
        max_workers=workers,
        io_delay_ms=io_delay_ms,
        direct_io=direct_io,
    ) as store:
        cache = ByteLRUCache(cache_bytes)
        engine = None
        dep_planner = None

        if use_prefetch:
            engine = PrefetchEngine(
                store=store,
                cache=cache,
                max_queue_size=max(32, lookahead * 4),
                max_workers=workers,
            )
            if strategy == "execution_aware":
                tensor_sizes = {r.name: r.nbytes for r in records}
                dep_planner = TensorDependencyPlanner(
                    plan=plan,
                    max_lookahead_steps=lookahead,
                    max_prefetch_bytes=max_prefetch_bytes,
                    tensor_sizes=tensor_sizes,
                )
                engine.dependency_planner = dep_planner

        manager = MemoryManager(
            store=store,
            ram_budget_bytes=cache_bytes,
            prefetch_engine=engine,
            manifest=manifest,
        )
        manager.ram = cache

        # Precompute sequential map for M1 sequential simulation
        storage_idx_map = {name: i for i, name in enumerate(storage_order)}

        start_time = time.perf_counter()

        for step in plan.steps:
            curr_node = step.node_name

            # Prefetch phase
            if use_prefetch and engine is not None:
                if strategy == "execution_aware":
                    # Graph dependency-driven prefetch
                    manager.prefetch_for_node(
                        current_node_or_step=curr_node,
                        lookahead=lookahead,
                    )
                elif strategy == "sequential":
                    # Sequential storage order lookahead
                    # Find highest tensor index accessed in this step
                    if step.required_tensors:
                        highest_idx = max(storage_idx_map.get(t, -1) for t in step.required_tensors)
                        if highest_idx >= 0:
                            seq_candidates = [
                                storage_order[j]
                                for j in range(highest_idx + 1, min(highest_idx + 1 + lookahead, len(storage_order)))
                            ]
                            manager.prefetch(seq_candidates)

            # Execution & demand access phase
            for tensor_name in step.required_tensors:
                t0 = time.perf_counter_ns()
                manager.get(tensor_name)
                latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)

            # Simulate computation
            if compute_ms > 0:
                time.sleep(compute_ms / 1000.0)

        if use_prefetch and engine is not None:
            engine.wait_all()
            engine.shutdown()

        elapsed_seconds = time.perf_counter() - start_time

    avg_lat = statistics.mean(latencies_ms) if latencies_ms else 0.0
    p50_lat = statistics.median(latencies_ms) if latencies_ms else 0.0
    p95_lat = (
        sorted(latencies_ms)[max(0, int(len(latencies_ms) * 0.95) - 1)]
        if latencies_ms
        else 0.0
    )

    m_stats = manager.stats
    c_stats = cache.stats()
    pf_stats = engine.stats() if engine is not None else {
        "requests": 0,
        "submitted": 0,
        "completed": 0,
        "consumed": 0,
        "unused": 0,
        "waited": 0,
        "too_late": 0,
        "bytes_prefetched": 0,
    }

    useful_count = sum(1 for e in manager.access_log if e.get("status") == "prefetch_useful")
    too_late_count = sum(1 for e in manager.access_log if e.get("status") == "prefetch_too_late")

    demand_reads = m_stats["ssd_reads"]
    prefetch_reads = pf_stats["completed"]
    total_reads = demand_reads + prefetch_reads

    demand_bytes = m_stats["bytes_read"]
    prefetch_bytes = pf_stats["bytes_prefetched"]
    total_bytes = demand_bytes + prefetch_bytes

    return {
        "strategy": strategy,
        "elapsed_seconds": elapsed_seconds,
        "avg_consumer_latency_ms": avg_lat,
        "p50_consumer_latency_ms": p50_lat,
        "p95_consumer_latency_ms": p95_lat,
        "demand_reads": demand_reads,
        "prefetch_reads": prefetch_reads,
        "total_storage_reads": total_reads,
        "demand_bytes_read": demand_bytes,
        "prefetch_bytes_read": prefetch_bytes,
        "total_bytes_read": total_bytes,
        "prefetch_submitted": pf_stats["submitted"],
        "prefetch_completed": pf_stats["completed"],
        "prefetch_consumed": pf_stats["consumed"],
        "prefetch_unused": pf_stats["unused"],
        "prefetch_waited": m_stats["prefetch_waits"],
        "prefetch_too_late": too_late_count,
        "prefetch_useful": useful_count,
        "cache_hits": m_stats["cache_hits"],
        "cache_evictions": c_stats["evictions"],
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    tensor_bytes = int(args.tensor_size_mb * 1024 * 1024)
    cache_bytes = int(args.cache_size_mb * 1024 * 1024)

    results: dict[str, Any] = {
        "config": {
            "tensor_size_mb": args.tensor_size_mb,
            "cache_size_mb": args.cache_size_mb,
            "compute_ms": args.compute_ms,
            "io_delay_ms": args.io_delay_ms,
            "lookahead": args.lookahead,
            "workload": args.workload,
        }
    }

    # Build workload
    if args.workload == "non_sequential":
        g, records, storage_order = build_deliberately_non_sequential_workload(tensor_bytes)
    else:
        g, records, storage_order = build_synthetic_transformer_workload(args.layers, tensor_bytes)

    create_fixture_file(args.file, records)
    plan = ExecutionPlanner.create_plan(g)

    # Run 3 strategies
    strategies = ["none", "sequential", "execution_aware"]
    strategy_results = {}

    for strat in strategies:
        res = run_execution_scenario(
            plan=plan,
            records=records,
            file_path=args.file,
            storage_order=storage_order,
            strategy=strat,
            cache_bytes=cache_bytes,
            compute_ms=args.compute_ms,
            io_delay_ms=args.io_delay_ms,
            lookahead=args.lookahead,
            workers=args.workers,
            direct_io=args.direct_io,
            max_prefetch_bytes=int(cache_bytes * 0.75),
        )
        strategy_results[strat] = res

    results["strategies"] = strategy_results

    # Print summary table
    print("\n" + "=" * 90)
    print(f"M2 PREFETCH BENCHMARK RESULTS ({args.workload.upper()} WORKLOAD)")
    print(f"Config: Tensor={args.tensor_size_mb}MB | Cache={args.cache_size_mb}MB | Compute={args.compute_ms}ms | IO-Delay={args.io_delay_ms}ms | Lookahead={args.lookahead}")
    print("=" * 90)
    header = f"{'Metric':<30} | {'No Prefetch':<15} | {'Sequential':<15} | {'Execution-Aware':<15}"
    print(header)
    print("-" * 90)

    keys = [
        ("Elapsed Time (s)", "elapsed_seconds", "{:.4f}s"),
        ("Avg Latency (ms)", "avg_consumer_latency_ms", "{:.4f}ms"),
        ("p50 Latency (ms)", "p50_consumer_latency_ms", "{:.4f}ms"),
        ("p95 Latency (ms)", "p95_consumer_latency_ms", "{:.4f}ms"),
        ("Demand Reads", "demand_reads", "{}"),
        ("Prefetch Reads", "prefetch_reads", "{}"),
        ("Total Storage Reads", "total_storage_reads", "{}"),
        ("Total MB Read", "total_bytes_read", lambda b: f"{b/(1024*1024):.1f}MB"),
        ("Useful Prefetches", "prefetch_useful", "{}"),
        ("Unused Prefetches", "prefetch_unused", "{}"),
        ("Prefetch Waited / Late", "prefetch_waited", "{}"),
        ("Cache Evictions", "cache_evictions", "{}"),
    ]

    for label, field_name, fmt in keys:
        vals = []
        for s in strategies:
            raw = strategy_results[s][field_name]
            if callable(fmt):
                vals.append(fmt(raw))
            else:
                vals.append(fmt.format(raw))
        print(f"{label:<30} | {vals[0]:<15} | {vals[1]:<15} | {vals[2]:<15}")
    print("=" * 90 + "\n")

    return results


def main() -> None:
    p = argparse.ArgumentParser(description="M2 Execution-Aware Prefetch Benchmark")
    p.add_argument("--file", type=Path, default=Path("benchmarks/data/m2_model.bin"))
    p.add_argument("--tensor-size-mb", type=float, default=2.0)
    p.add_argument("--layers", type=int, default=2, help="Layers in synthetic transformer")
    p.add_argument("--cache-size-mb", type=float, default=8.0)
    p.add_argument("--compute-ms", type=float, default=2.0)
    p.add_argument("--io-delay-ms", type=float, default=1.0)
    p.add_argument("--lookahead", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--direct-io", action="store_true")
    p.add_argument(
        "--workload",
        choices=["transformer", "non_sequential"],
        default="non_sequential",
        help="Workload type (non_sequential is the critical test)",
    )
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
