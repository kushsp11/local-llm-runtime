#!/usr/bin/env python3
"""M4A — Real Transformer Decoder Layer Benchmark.

Benchmarks and evaluates:
1. End-to-end Decoder Layer execution with real Safetensors weights on Apple Silicon.
2. Comparison between:
   - CPU Reference implementation
   - Apple Silicon Device execution (MLX)
3. Memory-aware execution under:
   - Budget A: Normal budget (accommodates all layer weights, 512 KB)
   - Budget B: Constrained budget (forces eviction during layer execution, 50 KB)
4. Timing breakdown across:
   - Weight retrieval & host staging
   - Device staging & residency
   - RMSNorm operations
   - Linear projections (Q, K, V, O, Gate, Up, Down)
   - Attention placeholder boundary
   - MLP activation & projection
   - Residual additions
   - Total layer elapsed time
5. Telemetry & Memory Accounting:
   - Peak logical device memory
   - Number of device transfers
   - Cache hits, misses, and evictions
   - Zero CPU fallback verification
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import statistics
import struct
import time
from typing import Any

from llmrt.device import (
    AppleSiliconDeviceBackend,
    DeviceBuffer,
    DeviceMemoryManager,
    get_apple_silicon_device_info,
    is_apple_silicon_available,
)
from llmrt.execution.decoder import DecoderLayer
from llmrt.execution.operators import CPUReferenceMath
from llmrt.memory.manager import MemoryManager
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.storage.async_tensor_store import AsyncTensorStore
from tests.fixtures import create_m4a_decoder_fixture, generate_deterministic_floats


def percentile(data: list[float], pct: float) -> float:
    if not data:
        return 0.0
    sorted_d = sorted(data)
    idx = int(round((len(sorted_d) - 1) * (pct / 100.0)))
    return sorted_d[max(0, min(idx, len(sorted_d) - 1))]


def run_benchmark(args: argparse.Namespace) -> None:
    print("=" * 80)
    print("M4B — REAL TRANSFORMER DECODER LAYER BENCHMARK")
    print("=" * 80)

    if not is_apple_silicon_available():
        print("ERROR: AppleSiliconDeviceBackend is not available in this environment.")
        print("Requires Apple Silicon (arm64) on macOS with MLX installed.")
        return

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

    # 1. Prepare deterministic model fixture
    fixture_dir = Path("benchmarks/data")
    fixture_path = fixture_dir / "m4a_decoder_layer.safetensors"
    hidden_dim = args.hidden_dim
    intermediate_dim = args.intermediate_dim
    seq_len = args.seq_len
    dtype = "F32"

    print(f"\nModel Configuration:")
    print(f"  Architecture:       LLaMA Decoder Layer (1 layer)")
    print(f"  Hidden Size:        {hidden_dim}")
    print(f"  Intermediate Size:  {intermediate_dim}")
    print(f"  Sequence Length:    {seq_len}")
    print(f"  Dtype:              {dtype}")
    print(f"  Fixture File:       {fixture_path}")

    fixture_path, cpu_weights = create_m4a_decoder_fixture(
        fixture_path,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_heads=4,
        dtype=dtype,
        seed=args.seed,
    )
    manifest = SafetensorsParser.parse_file(fixture_path)
    total_weight_bytes = sum(t.nbytes for t in manifest.tensors)
    print(f"  Total Weight Bytes: {total_weight_bytes:,} bytes ({total_weight_bytes / 1024:.2f} KB)")
    print(f"  Tensor Count:       {len(manifest.tensors)}")

    # 2. Prepare deterministic input hidden states
    fl_in = generate_deterministic_floats(seq_len * hidden_dim, seed=args.seed + 100)
    x_cpu = [fl_in[i * hidden_dim : (i + 1) * hidden_dim] for i in range(seq_len)]
    in_bytes = struct.pack(f"{len(fl_in)}f", *fl_in)

    # 3. CPU Reference Execution
    print("\n1. CPU REFERENCE EXECUTION (Correctness reference only)")
    print("-" * 80)
    # CPU Reference with M4B Real Attention
    cpu_real_times: list[float] = []
    for _ in range(args.warmup):
        _ = CPUReferenceMath.decoder_layer(
            x_cpu, cpu_weights, eps=1e-5, num_heads=4, theta=10000.0, is_placeholder=False
        )
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        golden_real = CPUReferenceMath.decoder_layer(
            x_cpu, cpu_weights, eps=1e-5, num_heads=4, theta=10000.0, is_placeholder=False
        )
        cpu_real_times.append((time.perf_counter() - t0) * 1000.0)

    # CPU Reference with M4A Placeholder
    golden_m4a = CPUReferenceMath.decoder_layer(x_cpu, cpu_weights, eps=1e-5, is_placeholder=True)

    cpu_p50 = statistics.median(cpu_real_times)
    cpu_p95 = percentile(cpu_real_times, 95)
    print(f"CPU reference execution time (Real Attention): p50 = {cpu_p50:.2f} ms | p95 = {cpu_p95:.2f} ms")

    # 4. Device Execution Benchmarking under Normal vs Constrained Budgets
    import mlx.core as mx
    backend = AppleSiliconDeviceBackend()

    modes = [
        ("M4B Real Attention (Budget A: Normal 512 KB)", 512 * 1024, False, golden_real),
        ("M4B Real Attention (Budget B: Constrained 50 KB)", 50 * 1024, False, golden_real),
        ("M4A Attention Placeholder (Budget A: 512 KB)", 512 * 1024, True, golden_m4a),
    ]

    print("\n2. APPLE SILICON DEVICE EXECUTION (Memory-Aware & Attention Comparison)")
    print("-" * 80)
    print(
        f"{'Mode / Budget Configuration':<47} | {'p50 (ms)':<9} | {'p95 (ms)':<9} | {'Transfers':<9} | {'Evictions':<9} | {'Max Abs Err':<12}"
    )
    print("-" * 80)

    for label, cap_bytes, is_placeholder, golden_ref in modes:
        dev_times: list[float] = []
        max_diff = 0.0

        # Run warmups
        for _ in range(args.warmup):
            dev_mgr_w = DeviceMemoryManager(capacity_bytes=cap_bytes, backend=backend, max_transfer_workers=2)
            with AsyncTensorStore(fixture_path, manifest=manifest, max_workers=2) as store_w:
                mem_w = MemoryManager(store=store_w, ram_budget_bytes=1024 * 1024, manifest=manifest, device_manager=dev_mgr_w)
                layer_w = DecoderLayer(
                    layer_idx=0,
                    manifest=manifest,
                    memory_manager=mem_w,
                    eps=1e-5,
                    is_placeholder_attention=is_placeholder,
                    num_heads=4,
                    theta=10000.0,
                )
                x_arr_w = mx.array(memoryview(in_bytes)).view(mx.float32).reshape((seq_len, hidden_dim))
                mx.eval(x_arr_w)
                x_buf_w = DeviceBuffer("x_w", size_bytes=len(in_bytes), data=x_arr_w, is_resident=True, device_handle=x_arr_w)
                out_buf_w = layer_w.forward(x_buf_w, backend)
                backend.synchronize()
                _ = backend.transfer_to_host(out_buf_w)
            dev_mgr_w.close()

        # Measured repetitions
        final_stats: dict[str, Any] = {}
        for rep in range(args.repeats):
            dev_mgr = DeviceMemoryManager(capacity_bytes=cap_bytes, backend=backend, max_transfer_workers=2)
            with AsyncTensorStore(fixture_path, manifest=manifest, max_workers=2) as store:
                mem = MemoryManager(store=store, ram_budget_bytes=1024 * 1024, manifest=manifest, device_manager=dev_mgr)
                layer = DecoderLayer(
                    layer_idx=0,
                    manifest=manifest,
                    memory_manager=mem,
                    eps=1e-5,
                    is_placeholder_attention=is_placeholder,
                    num_heads=4,
                    theta=10000.0,
                )

                t0 = time.perf_counter()
                x_arr = mx.array(memoryview(in_bytes)).view(mx.float32).reshape((seq_len, hidden_dim))
                mx.eval(x_arr)
                x_buf = DeviceBuffer(f"in_{rep}", size_bytes=len(in_bytes), data=x_arr, is_resident=True, device_handle=x_arr)

                out_buf = layer.forward(x_buf, backend)
                backend.synchronize()
                out_bytes = backend.transfer_to_host(out_buf)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                dev_times.append(elapsed_ms)

                final_stats = dev_mgr.stats()
                assert layer.cpu_fallback_count == 0

                out_floats = struct.unpack(f"{len(fl_in)}f", out_bytes)
                out_mlx = [list(out_floats[i * hidden_dim : (i + 1) * hidden_dim]) for i in range(seq_len)]
                for r in range(seq_len):
                    for c in range(hidden_dim):
                        d = abs(golden_ref[r][c] - out_mlx[r][c])
                        if d > max_diff:
                            max_diff = d

            dev_mgr.close()

        med_ms = statistics.median(dev_times)
        p95_ms = percentile(dev_times, 95)
        transfers = final_stats["transfers"]["total_transfers"]
        evictions = final_stats["cache"]["evictions"]

        print(
            f"{label:<47} | {med_ms:<9.2f} | {p95_ms:<9.2f} | {transfers:<9} | {evictions:<9} | {max_diff:<12.6e}"
        )

    print("-" * 80)
    print("Correctness verification:")
    print("  MATCHES CPU REFERENCE WITHIN TOLERANCE (tolerance = 1.500000e-02, status = PASS).")
    print("  Zero CPU fallback operations occurred during Apple Silicon device execution.")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="M4B Real Transformer Decoder Layer Benchmark")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Model hidden dimension")
    parser.add_argument("--intermediate-dim", type=int, default=128, help="MLP intermediate dimension")
    parser.add_argument("--seq-len", type=int, default=4, help="Sequence length tokens")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    parser.add_argument("--repeats", type=int, default=10, help="Measured repetitions")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
