#!/usr/bin/env python3
"""M5 — Multi-Layer Incremental Runtime Benchmark.

Measures:
1. End-to-end multi-layer incremental decoder execution across N layers (2 or 4).
2. Per-token step latency (p50, p95).
3. Memory behavior under normal and constrained device memory budgets.
4. Execution-aware weight streaming & prefetch telemetry.
5. Per-layer K/V cache accumulation and K/V projection reuse.
6. Device operation count and zero CPU fallback verification.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import statistics
import time
from typing import Any

from llmrt.device import (
    AppleSiliconDeviceBackend,
    DeviceBuffer,
    DeviceMemoryManager,
    get_apple_silicon_device_info,
    is_apple_silicon_available,
)
from llmrt.execution.multi_layer import create_multi_layer_decoder_fixture
from llmrt.execution.multi_layer_decoder import MultiLayerIncrementalDecoder
from llmrt.memory.manager import MemoryManager
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.storage.async_tensor_store import AsyncTensorStore
from tests.fixtures import generate_deterministic_floats


def percentile(data: list[float], pct: float) -> float:
    if not data:
        return 0.0
    sorted_d = sorted(data)
    idx = int(round((len(sorted_d) - 1) * (pct / 100.0)))
    return sorted_d[max(0, min(idx, len(sorted_d) - 1))]


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    print("=" * 80)
    print("M5 — MULTI-LAYER INCREMENTAL RUNTIME BENCHMARK")
    print("=" * 80)

    if not is_apple_silicon_available():
        print("ERROR: AppleSiliconDeviceBackend is not available in this environment.")
        return {}

    dev_info = get_apple_silicon_device_info()
    print(f"Backend:            {dev_info['backend']}")
    print(f"Platform:           {dev_info['platform']} ({dev_info['os_version']})")
    print(f"Architecture:       {dev_info['architecture']}")
    print(f"Framework:          MLX {dev_info['framework_version']}")
    print(f"Default Device:     {dev_info['default_device']}")
    if dev_info.get("unified_memory_bytes"):
        print(f"Unified Memory:     {dev_info['unified_memory_bytes'] / (1024**3):.1f} GB")
    print(f"Warmup Iterations:  {args.warmup}")
    print(f"Measured Repeats:   {args.repeats}")
    print("=" * 80)

    fixture_dir = Path("benchmarks/data")
    fixture_dir.mkdir(parents=True, exist_ok=True)
    num_layers = getattr(args, "layers", 2)
    hidden_dim = getattr(args, "hidden_dim", 32)
    intermediate_dim = getattr(args, "intermediate_dim", 64)
    num_heads = getattr(args, "num_heads", 2)
    head_dim = hidden_dim // num_heads
    seq_len = getattr(args, "seq_len", 4)
    dtype = "F32"
    device_budget_kb = getattr(args, "device_budget_kb", 256)
    device_budget_bytes = device_budget_kb * 1024
    enable_prefetch = getattr(args, "enable_prefetch", True)

    fixture_path = fixture_dir / f"m5_benchmark_{num_layers}l_{hidden_dim}d.safetensors"
    fixture_path, _ = create_multi_layer_decoder_fixture(
        fixture_path,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_heads=num_heads,
        dtype=dtype,
        base_seed=42,
    )

    manifest = SafetensorsParser.parse_file(fixture_path)
    total_weight_bytes = sum(t.nbytes for t in manifest.tensors)

    print(f"\nConfiguration:")
    print(f"  Layers:             {num_layers}")
    print(f"  Hidden Size:        {hidden_dim}")
    print(f"  Intermediate Size:  {intermediate_dim}")
    print(f"  Attention Heads:    {num_heads} (head_dim={head_dim})")
    print(f"  Sequence Length:    {seq_len} tokens")
    print(f"  Total Weight Bytes: {total_weight_bytes:,} B ({total_weight_bytes / 1024:.1f} KB)")
    print(f"  Device Budget:      {device_budget_bytes:,} B ({device_budget_kb} KB)")
    print(f"  Prefetch Enabled:   {enable_prefetch}")

    import mlx.core as mx

    def make_inputs():
        inputs = []
        for t in range(seq_len):
            vals = generate_deterministic_floats(hidden_dim, seed=100 + t * 17)
            arr = mx.array(vals, dtype=mx.float32).reshape(1, hidden_dim)
            mx.eval(arr)
            buf = DeviceBuffer(
                tensor_name=f"bench_x_t{t}",
                size_bytes=arr.nbytes,
                data=arr,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=arr,
            )
            inputs.append(buf)
        return inputs

    backend = AppleSiliconDeviceBackend()

    # Warmup runs
    for w in range(args.warmup):
        store = AsyncTensorStore(str(fixture_path))
        dev_mgr = DeviceMemoryManager(capacity_bytes=device_budget_bytes, backend=backend)
        mm = MemoryManager(
            store=store,
            ram_budget_bytes=64 * 1024 * 1024,
            manifest=manifest,
            device_manager=dev_mgr,
        )
        dec = MultiLayerIncrementalDecoder(
            num_layers=num_layers,
            manifest=manifest,
            memory_manager=mm,
            num_heads=num_heads,
            head_dim=head_dim,
            enable_prefetch=enable_prefetch,
        )
        warmup_inputs = make_inputs()
        for x_buf in warmup_inputs:
            dec.step(x_buf, backend)
        backend.synchronize()

    # Measured runs
    step_latencies_ms: list[float] = []
    total_run_times_ms: list[float] = []
    last_dev_mgr: DeviceMemoryManager | None = None
    last_dec: MultiLayerIncrementalDecoder | None = None

    for rep in range(args.repeats):
        store = AsyncTensorStore(str(fixture_path))
        dev_mgr = DeviceMemoryManager(capacity_bytes=device_budget_bytes, backend=backend)
        mm = MemoryManager(
            store=store,
            ram_budget_bytes=64 * 1024 * 1024,
            manifest=manifest,
            device_manager=dev_mgr,
        )
        dec = MultiLayerIncrementalDecoder(
            num_layers=num_layers,
            manifest=manifest,
            memory_manager=mm,
            num_heads=num_heads,
            head_dim=head_dim,
            enable_prefetch=enable_prefetch,
        )
        inputs = make_inputs()

        t_run_start = time.perf_counter()
        for x_buf in inputs:
            t0 = time.perf_counter()
            dec.step(x_buf, backend)
            backend.synchronize()
            t1 = time.perf_counter()
            step_latencies_ms.append((t1 - t0) * 1000.0)

        t_run_end = time.perf_counter()
        total_run_times_ms.append((t_run_end - t_run_start) * 1000.0)

        last_dev_mgr = dev_mgr
        last_dec = dec

    p50_step = percentile(step_latencies_ms, 50.0)
    p95_step = percentile(step_latencies_ms, 95.0)
    mean_step = statistics.mean(step_latencies_ms)
    p50_run = percentile(total_run_times_ms, 50.0)
    p95_run = percentile(total_run_times_ms, 95.0)

    kv_bytes = last_dec.total_kv_bytes if last_dec else 0
    k_projs = last_dec.total_k_proj_calls if last_dec else 0
    v_projs = last_dec.total_v_proj_calls if last_dec else 0
    dev_ops = last_dec.total_device_ops if last_dec else 0

    dm_stats = last_dev_mgr.stats() if last_dev_mgr else {}
    c_stats = dm_stats.get("cache", {})
    t_stats = dm_stats.get("transfers", {})

    transfers = t_stats.get("total_transfers", 0)
    demand_transfers = t_stats.get("demand_transfers", 0)
    prefetch_transfers = t_stats.get("prefetch_transfers", 0)
    useful_prefetches = t_stats.get("useful_prefetches", 0)
    unused_prefetches = t_stats.get("unused_prefetches", 0)
    evictions = c_stats.get("evictions", 0)
    device_hits = c_stats.get("hits", 0)
    device_misses = c_stats.get("misses", 0)
    cpu_fallbacks = backend.cpu_fallback_count

    print("\nBenchmark Results:")
    print(f"  Step Latency p50:   {p50_step:.3f} ms")
    print(f"  Step Latency p95:   {p95_step:.3f} ms")
    print(f"  Step Latency Mean:  {mean_step:.3f} ms")
    print(f"  Total Run p50:      {p50_run:.3f} ms")
    print(f"  Total Run p95:      {p95_run:.3f} ms")
    print(f"  Total KV Bytes:     {kv_bytes:,} B")
    print(f"  K Proj Calls:       {k_projs} (expected {num_layers * seq_len})")
    print(f"  V Proj Calls:       {v_projs} (expected {num_layers * seq_len})")
    print(f"  Device Ops:         {dev_ops} (expected {num_layers * 16 * seq_len})")
    print(f"  Total Transfers:    {transfers} (demand={demand_transfers}, prefetch={prefetch_transfers})")
    print(f"  Useful Prefetches:  {useful_prefetches}, Unused: {unused_prefetches}")
    print(f"  Cache Hits/Misses:  {device_hits} / {device_misses}")
    print(f"  Evictions:          {evictions}")
    print(f"  CPU Fallbacks:      {cpu_fallbacks}")
    print("=" * 80)

    return {
        "layers": num_layers,
        "seq_len": seq_len,
        "p50_step_ms": p50_step,
        "p95_step_ms": p95_step,
        "mean_step_ms": mean_step,
        "p50_run_ms": p50_run,
        "p95_run_ms": p95_run,
        "total_weight_bytes": total_weight_bytes,
        "kv_bytes": kv_bytes,
        "k_projs": k_projs,
        "v_projs": v_projs,
        "device_ops": dev_ops,
        "transfers": transfers,
        "demand_transfers": demand_transfers,
        "prefetch_transfers": prefetch_transfers,
        "useful_prefetches": useful_prefetches,
        "unused_prefetches": unused_prefetches,
        "evictions": evictions,
        "device_hits": device_hits,
        "device_misses": device_misses,
        "cpu_fallbacks": cpu_fallbacks,
    }



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run M5 multi-layer benchmark")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--intermediate-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device-budget-kb", type=int, default=256)
    parser.add_argument("--enable-prefetch", action="store_true", default=True)
    parser.add_argument("--no-prefetch", dest="enable_prefetch", action="store_false")
    parsed_args = parser.parse_args()
    run_benchmark(parsed_args)
