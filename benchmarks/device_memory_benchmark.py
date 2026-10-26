#!/usr/bin/env python3
"""M3B — Host RAM <-> Device Memory Coordination Benchmark.

Evaluates and compares:
1. Mode A: No Device Prefetch (Serialized demand transfers)
2. Mode B: Sequential Device Prefetch (Storage-order lookahead)
3. Mode C: Execution-Aware Device Prefetch (M2 graph dependency-driven staging)

Key Capabilities Demonstrated:
- Asynchronous Host -> Device transfer overlapping with simulated computation
- Hard device memory budget enforcement (used_bytes <= capacity_bytes)
- LRU eviction of eligible device tensors under memory pressure
- Avoidance of duplicate device transfers and irrelevant noise transfers
- Honest distinction between demand transfers, prefetch transfers, and cache hits
- Measurable compute/transfer overlap across a latency sweep
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

from llmrt.device import (
    DeviceMemoryError,
    DeviceMemoryManager,
    SimulatedDeviceBackend,
)
from llmrt.execution.dependency_planner import TensorDependencyPlanner
from llmrt.execution.graph import ExecutionGraph
from llmrt.execution.planner import ExecutionPlanner, ExecutionPlan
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


def build_deliberately_non_sequential_workload(
    tensor_bytes: int,
) -> tuple[ExecutionGraph, list[TensorRecord], list[str]]:
    """Build a graph where physical storage order differs radically from execution order.

    Storage Order:
      [A, B, C, X1, X2, X3, D, E, F, Y1, Y2, G, H]
    Execution DAG:
      A -> D -> E -> F -> G -> H
    Noise: B, C, X1, X2, X3, Y1, Y2 are completely unneeded in the active execution path!
    """
    g = ExecutionGraph("deliberately_non_sequential")
    storage_tensors = [
        "A", "B", "C", "X1", "X2", "X3", "D", "E", "F", "Y1", "Y2", "G", "H"
    ]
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


def build_transformer_workload(
    num_layers: int, tensor_bytes: int
) -> tuple[ExecutionGraph, list[TensorRecord], list[str]]:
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


def run_device_scenario(
    plan: ExecutionPlan,
    records: list[TensorRecord],
    file_path: Path,
    storage_order: list[str],
    strategy: str,  # "none", "sequential", "execution_aware"
    device_capacity_bytes: int,
    ram_capacity_bytes: int,
    compute_ms: float,
    transfer_latency_ms: float,
    lookahead: int,
    workers: int = 4,
) -> dict[str, Any]:
    manifest = ModelManifest(name="bench_device_model", source=str(file_path), tensors=records)
    step_latencies_ms: list[float] = []

    dev_backend = SimulatedDeviceBackend(transfer_latency_ms=transfer_latency_ms)
    dev_mgr = DeviceMemoryManager(
        capacity_bytes=device_capacity_bytes,
        backend=dev_backend,
        max_transfer_workers=workers,
    )

    with AsyncTensorStore(
        file_path,
        manifest=manifest,
        max_workers=workers,
        io_delay_ms=0.0,
    ) as store:
        ram_cache = ByteLRUCache(ram_capacity_bytes)
        prefetch_engine = PrefetchEngine(
            store=store,
            cache=ram_cache,
            max_queue_size=max(32, lookahead * 4),
            max_workers=workers,
        )

        tensor_sizes = {r.name: r.nbytes for r in records}
        dep_planner = TensorDependencyPlanner(
            plan=plan,
            max_lookahead_steps=lookahead,
            max_prefetch_bytes=device_capacity_bytes,
            tensor_sizes=tensor_sizes,
        )
        prefetch_engine.dependency_planner = dep_planner

        manager = MemoryManager(
            store=store,
            ram_budget_bytes=ram_capacity_bytes,
            prefetch_engine=prefetch_engine,
            manifest=manifest,
            device_manager=dev_mgr,
        )
        manager.ram = ram_cache

        storage_idx_map = {name: i for i, name in enumerate(storage_order)}
        execution_trace: list[str] = []

        total_compute_latency_s = 0.0
        start_time = time.perf_counter()

        for step in plan.steps:
            step_t0 = time.perf_counter_ns()
            curr_node = step.node_name

            # 1. Device Prefetch Staging Phase
            if strategy == "execution_aware":
                manager.prefetch_for_device(curr_node, lookahead=lookahead)
            elif strategy == "sequential":
                if step.required_tensors:
                    highest_idx = max(storage_idx_map.get(t, -1) for t in step.required_tensors)
                    if highest_idx >= 0:
                        seq_candidates = [
                            storage_order[j]
                            for j in range(highest_idx + 1, min(highest_idx + 1 + lookahead, len(storage_order)))
                        ]
                        for c in seq_candidates:
                            if not dev_mgr.is_resident(c):
                                manager.prefetch_for_device(candidates=[c])

            # 2. Demand execution phase: Get device buffers
            for tensor_name in step.required_tensors:
                buf = manager.get_device_buffer(tensor_name)
                # Verify residency
                if not buf.is_resident:
                    raise RuntimeError(f"Buffer {tensor_name} failed to become device-resident")
                execution_trace.append(tensor_name)

            # 3. Simulate computation (overlapping with any in-flight transfers)
            if compute_ms > 0:
                c0 = time.perf_counter()
                time.sleep(compute_ms / 1000.0)
                total_compute_latency_s += (time.perf_counter() - c0)

            step_latencies_ms.append((time.perf_counter_ns() - step_t0) / 1e6)

        total_elapsed_s = time.perf_counter() - start_time
        dev_mgr.shutdown()

    # Collect stats
    dev_stats = dev_mgr.stats()
    d_cache = dev_stats["cache"]
    d_trans = dev_stats["transfers"]

    peak_bytes = d_cache["peak_bytes"]
    assert peak_bytes <= device_capacity_bytes, (
        f"HARD BUDGET VIOLATION: peak_bytes {peak_bytes} > capacity {device_capacity_bytes}"
    )

    avg_transfer_lat_ms = (
        (d_trans["transfer_latency_total_s"] / d_trans["total_transfers"] * 1000.0)
        if d_trans["total_transfers"] > 0
        else 0.0
    )
    avg_compute_lat_ms = (
        (total_compute_latency_s / len(plan.steps) * 1000.0) if plan.steps else 0.0
    )

    p50_step = statistics.median(step_latencies_ms) if step_latencies_ms else 0.0
    p95_step = (
        statistics.quantiles(step_latencies_ms, n=20)[18]
        if len(step_latencies_ms) >= 20
        else (max(step_latencies_ms) if step_latencies_ms else 0.0)
    )

    return {
        "strategy": strategy,
        "elapsed_seconds": total_elapsed_s,
        "avg_compute_latency_ms": avg_compute_lat_ms,
        "avg_transfer_latency_ms": avg_transfer_lat_ms,
        "p50_step_latency_ms": p50_step,
        "p95_step_latency_ms": p95_step,
        "device_transfers": d_trans["total_transfers"],
        "device_transfer_bytes": d_trans["transferred_bytes"],
        "demand_transfer_bytes": d_trans["demand_transferred_bytes"],
        "prefetch_transfer_bytes": d_trans["prefetch_transferred_bytes"],
        "device_cache_hits": d_cache["hits"],
        "device_cache_misses": d_cache["misses"],
        "device_evictions": d_cache["evictions"],
        "useful_device_prefetches": d_trans["useful_prefetches"],
        "unused_device_prefetches": d_trans["unused_prefetches"],
        "demand_device_transfers": d_trans["demand_transfers"],
        "prefetch_device_transfers": d_trans["prefetch_transfers"],
        "duplicate_transfer_requests": d_trans["duplicate_requests"],
        "failed_transfers": d_trans["failed_transfers"],
        "peak_device_memory_bytes": peak_bytes,
        "configured_device_capacity_bytes": device_capacity_bytes,
        "budget_violation": peak_bytes > device_capacity_bytes,
        "execution_trace": execution_trace,
    }


def run_benchmark(args: argparse.Namespace) -> None:
    print("=" * 80)
    print("M3B — HOST RAM <-> DEVICE MEMORY COORDINATION BENCHMARK")
    print("=" * 80)
    print("NOTE: Simulated device transfer and compute latencies are used.")
    print("      This benchmark demonstrates memory hierarchy scheduling, bounded residency,")
    print("      and transfer/compute overlap, NOT physical GPU/Apple Silicon performance.")
    print("=" * 80)

    tensor_bytes = int(args.tensor_size_mb * 1024 * 1024)
    device_capacity_bytes = int(args.device_capacity_mb * 1024 * 1024)
    ram_capacity_bytes = device_capacity_bytes * 2
    lookahead = args.lookahead
    compute_ms = args.compute_latency_ms
    transfer_ms = args.transfer_latency_ms
    workers = args.workers

    # 1. Build Workload
    if args.workload == "non_sequential":
        graph, records, storage_order = build_deliberately_non_sequential_workload(tensor_bytes)
        print(f"Workload: Deliberately Non-Sequential (Storage order != Execution DAG)")
    else:
        graph, records, storage_order = build_transformer_workload(args.layers, tensor_bytes)
        print(f"Workload: Synthetic Transformer ({args.layers} layers)")

    file_path = args.file
    create_fixture_file(file_path, records)

    plan = ExecutionPlanner.create_plan(graph)

    print(f"Total Tensors: {len(records)} ({len(records) * tensor_bytes / (1024*1024):.1f} MB)")
    print(f"Device Capacity: {args.device_capacity_mb:.1f} MB | Tensor Size: {args.tensor_size_mb:.1f} MB")
    print(f"Transfer Latency: {transfer_ms:.1f} ms | Compute Latency: {compute_ms:.1f} ms | Lookahead: {lookahead}\n")

    # 2. Run Modes A, B, C
    modes = [
        ("Mode A (No Prefetch / Serialized)", "none"),
        ("Mode B (Sequential Lookahead)", "sequential"),
        ("Mode C (Execution-Aware Lookahead)", "execution_aware"),
    ]

    results: dict[str, dict[str, Any]] = {}

    for label, strat in modes:
        print(f"--- Running {label} ---")
        res = run_device_scenario(
            plan=plan,
            records=records,
            file_path=file_path,
            storage_order=storage_order,
            strategy=strat,
            device_capacity_bytes=device_capacity_bytes,
            ram_capacity_bytes=ram_capacity_bytes,
            compute_ms=compute_ms,
            transfer_latency_ms=transfer_ms,
            lookahead=lookahead,
            workers=workers,
        )
        results[strat] = res
        print(f"  Elapsed: {res['elapsed_seconds']:.4f}s | p50 step: {res['p50_step_latency_ms']:.2f}ms | p95 step: {res['p95_step_latency_ms']:.2f}ms")
        print(f"  Device Transfers: {res['device_transfers']} (Demand: {res['demand_device_transfers']}, Prefetch: {res['prefetch_device_transfers']})")
        print(f"  Cache Hits: {res['device_cache_hits']} | Misses: {res['device_cache_misses']} | Evictions: {res['device_evictions']}")
        print(f"  Peak Device Memory: {res['peak_device_memory_bytes'] / (1024*1024):.2f} MB / {device_capacity_bytes / (1024*1024):.2f} MB (Violation: {res['budget_violation']})")
        print()

    # Verify Correctness Independence (Identical logical execution traces)
    traces = [r["execution_trace"] for r in results.values()]
    for t in traces[1:]:
        assert t == traces[0], "Correctness Independence Failure: Execution traces differed across modes!"

    # Calculate Explicit Speedups
    elapsed_a = results["none"]["elapsed_seconds"]
    elapsed_b = results["sequential"]["elapsed_seconds"]
    elapsed_c = results["execution_aware"]["elapsed_seconds"]

    speedup_c_vs_a = ((elapsed_a - elapsed_c) / elapsed_a) * 100.0 if elapsed_a > 0 else 0.0
    speedup_b_vs_a = ((elapsed_a - elapsed_b) / elapsed_a) * 100.0 if elapsed_a > 0 else 0.0
    speedup_c_vs_b = ((elapsed_b - elapsed_c) / elapsed_b) * 100.0 if elapsed_b > 0 else 0.0

    # Prefetch efficiency
    pref_b = results["sequential"]["prefetch_device_transfers"]
    useful_b = results["sequential"]["useful_device_prefetches"]
    unused_b = results["sequential"]["unused_device_prefetches"]
    ratio_b = (useful_b / pref_b * 100.0) if pref_b > 0 else 0.0

    pref_c = results["execution_aware"]["prefetch_device_transfers"]
    useful_c = results["execution_aware"]["useful_device_prefetches"]
    unused_c = results["execution_aware"]["unused_device_prefetches"]
    ratio_c = (useful_c / pref_c * 100.0) if pref_c > 0 else 0.0

    # Transfer reduction
    tot_trans_b = results["sequential"]["device_transfers"]
    tot_trans_c = results["execution_aware"]["device_transfers"]
    trans_reduction = ((tot_trans_b - tot_trans_c) / tot_trans_b * 100.0) if tot_trans_b > 0 else 0.0
    unused_reduction = ((unused_b - unused_c) / unused_b * 100.0) if unused_b > 0 else 0.0

    print("=" * 88)
    print("COMPARATIVE SUMMARY")
    print("=" * 88)
    print(f"{'Metric':<36} | {'Mode A (None)':<14} | {'Mode B (Seq)':<14} | {'Mode C (Exec-Aware)':<16}")
    print("-" * 88)
    print(f"{'Elapsed Wall-Clock (s)':<36} | {results['none']['elapsed_seconds']:<14.4f} | {results['sequential']['elapsed_seconds']:<14.4f} | {results['execution_aware']['elapsed_seconds']:<16.4f}")
    print(f"{'p50 Step Latency (ms)':<36} | {results['none']['p50_step_latency_ms']:<14.2f} | {results['sequential']['p50_step_latency_ms']:<14.2f} | {results['execution_aware']['p50_step_latency_ms']:<16.2f}")
    print(f"{'p95 Step Latency (ms)':<36} | {results['none']['p95_step_latency_ms']:<14.2f} | {results['sequential']['p95_step_latency_ms']:<14.2f} | {results['execution_aware']['p95_step_latency_ms']:<16.2f}")
    print(f"{'Demand Device Transfers':<36} | {results['none']['demand_device_transfers']:<14} | {results['sequential']['demand_device_transfers']:<14} | {results['execution_aware']['demand_device_transfers']:<16}")
    print(f"{'Prefetch Device Transfers':<36} | {results['none']['prefetch_device_transfers']:<14} | {results['sequential']['prefetch_device_transfers']:<14} | {results['execution_aware']['prefetch_device_transfers']:<16}")
    print(f"{'Total Device Transfers':<36} | {results['none']['device_transfers']:<14} | {results['sequential']['device_transfers']:<14} | {results['execution_aware']['device_transfers']:<16}")
    print(f"{'Demand Transfer Bytes (MB)':<36} | {results['none']['demand_transfer_bytes']/(1024*1024):<14.2f} | {results['sequential']['demand_transfer_bytes']/(1024*1024):<14.2f} | {results['execution_aware']['demand_transfer_bytes']/(1024*1024):<16.2f}")
    print(f"{'Prefetch Transfer Bytes (MB)':<36} | {results['none']['prefetch_transfer_bytes']/(1024*1024):<14.2f} | {results['sequential']['prefetch_transfer_bytes']/(1024*1024):<14.2f} | {results['execution_aware']['prefetch_transfer_bytes']/(1024*1024):<16.2f}")
    print(f"{'Total Transfer Bytes (MB)':<36} | {results['none']['device_transfer_bytes']/(1024*1024):<14.2f} | {results['sequential']['device_transfer_bytes']/(1024*1024):<14.2f} | {results['execution_aware']['device_transfer_bytes']/(1024*1024):<16.2f}")
    print(f"{'Useful Prefetches':<36} | {results['none']['useful_device_prefetches']:<14} | {results['sequential']['useful_device_prefetches']:<14} | {results['execution_aware']['useful_device_prefetches']:<16}")
    print(f"{'Unused (Wasted) Prefetches':<36} | {results['none']['unused_device_prefetches']:<14} | {results['sequential']['unused_device_prefetches']:<14} | {results['execution_aware']['unused_device_prefetches']:<16}")
    print(f"{'Useful Prefetch Ratio (%)':<36} | {'N/A':<14} | {ratio_b:<13.1f}% | {ratio_c:<15.1f}%")
    print(f"{'Device Evictions':<36} | {results['none']['device_evictions']:<14} | {results['sequential']['device_evictions']:<14} | {results['execution_aware']['device_evictions']:<16}")
    print(f"{'Peak Device Memory (MB)':<36} | {results['none']['peak_device_memory_bytes']/(1024*1024):<14.2f} | {results['sequential']['peak_device_memory_bytes']/(1024*1024):<14.2f} | {results['execution_aware']['peak_device_memory_bytes']/(1024*1024):<16.2f}")
    print(f"{'Device Budget Violation':<36} | {'NO':<14} | {'NO':<14} | {'NO':<16}")
    print("-" * 88)
    print("SPEEDUP & EFFICIENCY ANALYSIS (EXPLICIT BASELINES):")
    print(f"  * Mode C (Execution-Aware) vs Mode A (Serialized):   {speedup_c_vs_a:.2f}% wall-clock reduction")
    print(f"  * Mode B (Sequential) vs Mode A (Serialized):        {speedup_b_vs_a:.2f}% wall-clock reduction")
    print(f"  * Mode C (Execution-Aware) vs Mode B (Sequential):   {speedup_c_vs_b:.2f}% wall-clock reduction")
    print(f"  * Total Device Transfers (Mode C vs Mode B):         {tot_trans_b} -> {tot_trans_c} ({trans_reduction:.1f}% traffic reduction)")
    print(f"  * Wasted Prefetches (Mode C vs Mode B):              {unused_b} -> {unused_c} ({unused_reduction:.1f}% waste reduction)")
    print("=" * 88)

    # 3. Latency Sweep for Overlap Analysis
    if not args.no_sweep:
        print("\n" + "=" * 80)
        print("LATENCY SWEEP: COMPUTE / TRANSFER OVERLAP ANALYSIS")
        print("=" * 80)
        print(f"{'Transfer (ms)':<14} | {'Compute (ms)':<14} | {'Mode A (s)':<12} | {'Mode C (s)':<12} | {'Overlap Speedup':<16}")
        print("-" * 75)
        sweep_points = [(1.0, 0.0), (1.0, 2.0), (2.0, 2.0), (2.0, 5.0), (5.0, 5.0)]
        for t_ms, c_ms in sweep_points:
            s_a = run_device_scenario(
                plan=plan,
                records=records,
                file_path=file_path,
                storage_order=storage_order,
                strategy="none",
                device_capacity_bytes=device_capacity_bytes,
                ram_capacity_bytes=ram_capacity_bytes,
                compute_ms=c_ms,
                transfer_latency_ms=t_ms,
                lookahead=lookahead,
                workers=workers,
            )
            s_c = run_device_scenario(
                plan=plan,
                records=records,
                file_path=file_path,
                storage_order=storage_order,
                strategy="execution_aware",
                device_capacity_bytes=device_capacity_bytes,
                ram_capacity_bytes=ram_capacity_bytes,
                compute_ms=c_ms,
                transfer_latency_ms=t_ms,
                lookahead=lookahead,
                workers=workers,
            )
            ea = s_a["elapsed_seconds"]
            ec = s_c["elapsed_seconds"]
            sp = ((ea - ec) / ea) * 100.0 if ea > 0 else 0.0
            print(f"{t_ms:<14.1f} | {c_ms:<14.1f} | {ea:<12.4f} | {ec:<12.4f} | {sp:<15.2f}%")
        print("-" * 75)

    if args.json:
        print("\n--- JSON OUTPUT ---")
        output_data = {
            "config": {
                "tensor_size_mb": args.tensor_size_mb,
                "device_capacity_mb": args.device_capacity_mb,
                "transfer_latency_ms": transfer_ms,
                "compute_latency_ms": compute_ms,
                "lookahead": lookahead,
                "workload": args.workload,
            },
            "results": {k: {m: v for m, v in val.items() if m != "execution_trace"} for k, val in results.items()},
        }
        print(json.dumps(output_data, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="M3B Host RAM <-> Device Memory Coordination Benchmark")
    parser.add_argument("--device-capacity-mb", type=float, default=8.0, help="Device memory capacity in MB")
    parser.add_argument("--tensor-size-mb", type=float, default=2.0, help="Tensor size in MB")
    parser.add_argument("--transfer-latency-ms", type=float, default=2.0, help="Simulated host->device transfer latency")
    parser.add_argument("--compute-latency-ms", type=float, default=2.0, help="Simulated compute latency per node")
    parser.add_argument("--layers", type=int, default=2, help="Number of layers if transformer workload")
    parser.add_argument("--lookahead", type=int, default=3, help="Prefetch lookahead window")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent transfer worker threads")
    parser.add_argument("--workload", choices=["non_sequential", "transformer"], default="non_sequential")
    parser.add_argument("--no-sweep", action="store_true", help="Skip compute/transfer latency sweep")
    parser.add_argument("--json", action="store_true", help="Output summary in JSON")
    parser.add_argument("--file", type=Path, default=Path("benchmarks/data/m3b_device_model.bin"))

    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
