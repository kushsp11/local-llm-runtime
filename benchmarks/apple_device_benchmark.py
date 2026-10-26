#!/usr/bin/env python3
"""M3C — Real Apple Silicon Device Benchmark (Hardened).

Evaluates:
1. Retained Benchmarks (64x64, 256x256, 512x512, 1024x1024 matmul sweep) with warmups >= 3,
   measured repetitions >= 10, reporting min, median (p50), p95, max, and explicit timing breakdown:
   - Allocation time
   - Host -> Device staging time
   - Compute kernel dispatch time
   - Synchronization time
   - Device -> Host readback time
   - Total elapsed time
2. Unified Memory Staging Sweep (1MB to 256MB) reporting framework-managed ingestion/readback rates
   using Apple unified-memory terminology.
3. Explicit Overlap Experiment (Experiments A through F):
   - Exp A: CPU-only workload
   - Exp B: MLX unified-memory staging only
   - Exp C: Serialized (Stage -> Synchronize -> CPU)
   - Exp D: Background staging via stage_async() concurrent with CPU workload
   - Exp E: MLX compute operation (GPU matmul)
   - Exp F: Staging + MLX compute concurrent execution
"""
from __future__ import annotations

import argparse
import os
import platform
import statistics
import time
from typing import Any

from llmrt.device import (
    AppleSiliconDeviceBackend,
    DeviceMemoryManager,
    get_apple_silicon_device_info,
    is_apple_silicon_available,
)


def percentile(data: list[float], pct: float) -> float:
    """Compute percentile value (0..100) from list of floats."""
    if not data:
        return 0.0
    sorted_d = sorted(data)
    idx = int(round((len(sorted_d) - 1) * (pct / 100.0)))
    return sorted_d[max(0, min(idx, len(sorted_d) - 1))]


def run_cpu_reference_matmul(size: int, warmup: int = 3, repeats: int = 10) -> dict[str, float]:
    """Run CPU matrix multiplication using MLX CPU stream with warmups and percentiles."""
    import mlx.core as mx

    # Warmup
    for _ in range(warmup):
        a_w = mx.ones((size, size), dtype=mx.float32, stream=mx.cpu)
        b_w = mx.ones((size, size), dtype=mx.float32, stream=mx.cpu) * 1.5
        mx.eval(a_w, b_w)
        c_w = mx.matmul(a_w, b_w, stream=mx.cpu)
        mx.eval(c_w)

    times_ms: list[float] = []
    for _ in range(repeats):
        a_cpu = mx.ones((size, size), dtype=mx.float32, stream=mx.cpu)
        b_cpu = mx.ones((size, size), dtype=mx.float32, stream=mx.cpu) * 1.5
        mx.eval(a_cpu, b_cpu)

        t0 = time.perf_counter()
        c_cpu = mx.matmul(a_cpu, b_cpu, stream=mx.cpu)
        mx.eval(c_cpu)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed_ms)

    return {
        "min": min(times_ms),
        "median": statistics.median(times_ms),
        "p95": percentile(times_ms, 95),
        "max": max(times_ms),
    }


def run_apple_device_matmul(
    size: int,
    backend: AppleSiliconDeviceBackend,
    warmup: int = 3,
    repeats: int = 10,
) -> dict[str, Any]:
    """Benchmark a real GPU/Metal matrix multiplication on Apple Silicon via MLX with detailed timing breakdown."""
    import mlx.core as mx

    # Generate test host bytes (M x K and K x N in float32 = 4 bytes per element)
    n_bytes = size * size * 4
    raw_data_a = os.urandom(min(n_bytes, 1024 * 1024))
    raw_data_a = (raw_data_a * (n_bytes // len(raw_data_a) + 1))[:n_bytes]
    raw_data_b = (raw_data_a[:n_bytes])

    # Warmup runs (>= 3)
    for _ in range(warmup):
        buf_a = backend.transfer_to_device("warmup_a", raw_data_a)
        buf_b = backend.transfer_to_device("warmup_b", raw_data_b)
        a_mat = buf_a.device_handle.view(mx.float32).reshape((size, size))
        b_mat = buf_b.device_handle.view(mx.float32).reshape((size, size))
        c_mat = mx.matmul(a_mat, b_mat)
        mx.eval(c_mat)
        backend.synchronize()
        _ = bytes(memoryview(c_mat))

    alloc_times: list[float] = []
    transfer_h2d_times: list[float] = []
    compute_times: list[float] = []
    sync_times: list[float] = []
    transfer_d2h_times: list[float] = []
    total_times: list[float] = []

    for _ in range(repeats):
        t_start = time.perf_counter()

        # 1. Host -> Device transfer (MLX array ingestion)
        t_h2d_0 = time.perf_counter()
        buf_a = backend.transfer_to_device("bench_a", raw_data_a)
        buf_b = backend.transfer_to_device("bench_b", raw_data_b)
        t_h2d = (time.perf_counter() - t_h2d_0) * 1000.0

        # Reshape to 2D view
        t_alloc_0 = time.perf_counter()
        a_mat = buf_a.device_handle.view(mx.float32).reshape((size, size))
        b_mat = buf_b.device_handle.view(mx.float32).reshape((size, size))
        t_alloc = (time.perf_counter() - t_alloc_0) * 1000.0

        # 2. Compute dispatch (lazy evaluation graph construction)
        t_comp_0 = time.perf_counter()
        c_mat = mx.matmul(a_mat, b_mat)
        t_comp = (time.perf_counter() - t_comp_0) * 1000.0

        # 3. Synchronization (forcing stream evaluation on GPU)
        t_sync_0 = time.perf_counter()
        mx.eval(c_mat)
        backend.synchronize()
        t_sync = (time.perf_counter() - t_sync_0) * 1000.0

        # 4. Device -> Host readback
        t_d2h_0 = time.perf_counter()
        readback_bytes = bytes(memoryview(c_mat))
        t_d2h = (time.perf_counter() - t_d2h_0) * 1000.0

        t_total = (time.perf_counter() - t_start) * 1000.0

        alloc_times.append(t_alloc)
        transfer_h2d_times.append(t_h2d)
        compute_times.append(t_comp)
        sync_times.append(t_sync)
        transfer_d2h_times.append(t_d2h)
        total_times.append(t_total)

    return {
        "alloc_ms": statistics.median(alloc_times),
        "h2d_ms": statistics.median(transfer_h2d_times),
        "compute_ms": statistics.median(compute_times),
        "sync_ms": statistics.median(sync_times),
        "d2h_ms": statistics.median(transfer_d2h_times),
        "total_min": min(total_times),
        "total_median": statistics.median(total_times),
        "total_p95": percentile(total_times, 95),
        "total_max": max(total_times),
        "compute_sync_median": statistics.median([c + s for c, s in zip(compute_times, sync_times)]),
    }


def run_staging_sweep(
    backend: AppleSiliconDeviceBackend,
    sizes_mb: list[int],
    warmup: int = 3,
    repeats: int = 10,
) -> list[dict[str, Any]]:
    """Benchmark raw framework unified-memory staging throughput across sizes."""
    results: list[dict[str, Any]] = []

    for mb in sizes_mb:
        n_bytes = mb * 1024 * 1024
        raw = os.urandom(min(n_bytes, 4 * 1024 * 1024))
        payload = (raw * (n_bytes // len(raw) + 1))[:n_bytes]

        # Warmup (>= 3)
        for _ in range(warmup):
            w_buf = backend.transfer_to_device("warmup", payload)
            _ = backend.transfer_to_host(w_buf)

        h2d_times: list[float] = []
        d2h_times: list[float] = []

        for _ in range(repeats):
            # H2D staging
            t0 = time.perf_counter()
            buf = backend.transfer_to_device(f"t_{mb}mb", payload)
            backend.synchronize()
            t_h2d = time.perf_counter() - t0
            h2d_times.append(t_h2d)

            # D2H readback
            t1 = time.perf_counter()
            rb = backend.transfer_to_host(buf)
            backend.synchronize()
            t_d2h = time.perf_counter() - t1
            d2h_times.append(t_d2h)

            assert len(rb) == len(payload)

        med_h2d = statistics.median(h2d_times)
        p95_h2d = percentile(h2d_times, 95)
        med_d2h = statistics.median(d2h_times)
        p95_d2h = percentile(d2h_times, 95)

        # Effective staging throughput in GB/s
        h2d_gb_s = (n_bytes / (1024**3)) / med_h2d if med_h2d > 0 else 0.0
        d2h_gb_s = (n_bytes / (1024**3)) / med_d2h if med_d2h > 0 else 0.0

        results.append({
            "size_mb": mb,
            "h2d_median_ms": med_h2d * 1000.0,
            "h2d_p95_ms": p95_h2d * 1000.0,
            "h2d_rate_gb_s": h2d_gb_s,
            "d2h_median_ms": med_d2h * 1000.0,
            "d2h_p95_ms": p95_d2h * 1000.0,
            "d2h_rate_gb_s": d2h_gb_s,
        })

    return results


def run_overlap_experiment(
    backend: AppleSiliconDeviceBackend,
    warmup: int = 3,
    repeats: int = 10,
) -> dict[str, Any]:
    """Explicitly measure concurrency and overlap across Experiments A through F."""
    import mlx.core as mx

    staging_bytes = 64 * 1024 * 1024  # 64 MB
    raw_payload = os.urandom(1024 * 1024) * 64
    cpu_iterations = 2_500_000

    def cpu_workload() -> int:
        total = 0
        for i in range(cpu_iterations):
            total += (i ^ 0x55555555) & 0xFF
        return total

    # Setup matrices for compute (2048 x 2048 float32 ~ 33.5M FLOPs / kernel)
    mat_dim = 2048
    m1 = mx.random.uniform(shape=(mat_dim, mat_dim))
    m2 = mx.random.uniform(shape=(mat_dim, mat_dim))
    mx.eval(m1, m2)
    backend.synchronize()

    # Warmup
    for _ in range(warmup):
        _ = cpu_workload()
        w_b = backend.transfer_to_device("ov_warmup", raw_payload[: 1024 * 1024])
        backend.synchronize()
        c_w = mx.matmul(m1, m2)
        mx.eval(c_w)
        backend.synchronize()

    # Experiment A: CPU Workload Only
    exp_a_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = cpu_workload()
        exp_a_times.append((time.perf_counter() - t0) * 1000.0)

    # Experiment B: MLX Staging Only (64 MB)
    exp_b_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        b_buf = backend.transfer_to_device("exp_b", raw_payload)
        backend.synchronize()
        exp_b_times.append((time.perf_counter() - t0) * 1000.0)

    # Experiment C: Serialized (Stage -> Synchronize -> CPU Workload)
    exp_c_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        b_buf = backend.transfer_to_device("exp_c", raw_payload)
        backend.synchronize()
        _ = cpu_workload()
        exp_c_times.append((time.perf_counter() - t0) * 1000.0)

    # Experiment D: Background Staging (stage_async() in worker thread while main thread runs CPU Workload)
    exp_d_times: list[float] = []
    mgr = DeviceMemoryManager(capacity_bytes=512 * 1024 * 1024, backend=backend, max_transfer_workers=2)
    for idx in range(repeats):
        t0 = time.perf_counter()
        t_name = f"exp_d_{idx}"
        future = mgr.stage_async(t_name, host_data_supplier=lambda: raw_payload, is_prefetch=True)
        assert future is not None
        _ = cpu_workload()
        dev_b = future.result()
        backend.synchronize()
        exp_d_times.append((time.perf_counter() - t0) * 1000.0)
    mgr.close()

    # Experiment E: MLX Compute Only (GPU 2048x2048 matmul + sync)
    exp_e_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        c_out = mx.matmul(m1, m2)
        mx.eval(c_out)
        backend.synchronize()
        exp_e_times.append((time.perf_counter() - t0) * 1000.0)

    # Experiment F: Staging + MLX Compute (Background staging concurrent with GPU matmul)
    exp_f_times: list[float] = []
    mgr_f = DeviceMemoryManager(capacity_bytes=512 * 1024 * 1024, backend=backend, max_transfer_workers=2)
    for idx in range(repeats):
        t0 = time.perf_counter()
        t_name = f"exp_f_{idx}"
        future = mgr_f.stage_async(t_name, host_data_supplier=lambda: raw_payload, is_prefetch=True)
        assert future is not None
        c_out = mx.matmul(m1, m2)
        mx.eval(c_out)
        backend.synchronize()
        dev_b = future.result()
        backend.synchronize()
        exp_f_times.append((time.perf_counter() - t0) * 1000.0)
    mgr_f.close()

    return {
        "exp_a_cpu_median_ms": statistics.median(exp_a_times),
        "exp_a_cpu_p95_ms": percentile(exp_a_times, 95),
        "exp_b_stage_median_ms": statistics.median(exp_b_times),
        "exp_b_stage_p95_ms": percentile(exp_b_times, 95),
        "exp_c_serial_median_ms": statistics.median(exp_c_times),
        "exp_c_serial_p95_ms": percentile(exp_c_times, 95),
        "exp_d_bg_stage_median_ms": statistics.median(exp_d_times),
        "exp_d_bg_stage_p95_ms": percentile(exp_d_times, 95),
        "exp_e_compute_median_ms": statistics.median(exp_e_times),
        "exp_e_compute_p95_ms": percentile(exp_e_times, 95),
        "exp_f_stage_compute_median_ms": statistics.median(exp_f_times),
        "exp_f_stage_compute_p95_ms": percentile(exp_f_times, 95),
    }


def run_benchmark(args: argparse.Namespace) -> None:
    print("=" * 80)
    print("M3C — APPLE SILICON REAL DEVICE BACKEND BENCHMARK (HARDENED)")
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

    backend = AppleSiliconDeviceBackend()

    # 1. Retained Matrix Multiplication Sweep vs CPU Reference
    print("\n1. REAL TENSOR OPERATION BENCHMARK (Float32 Matrix Multiplication)")
    print("-" * 80)
    print(
        f"{'Matrix Size':<12} | {'CPU p50':<9} | {'Dev p50':<9} | {'Dev p95':<9} | {'Compute+Sync':<14} | {'Speedup':<9}"
    )
    print("-" * 80)

    sizes = [64, 256, 512, 1024]
    for s in sizes:
        cpu_res = run_cpu_reference_matmul(s, warmup=args.warmup, repeats=args.repeats)
        dev_res = run_apple_device_matmul(s, backend, warmup=args.warmup, repeats=args.repeats)

        cpu_p50 = cpu_res["median"]
        dev_p50 = dev_res["total_median"]
        dev_p95 = dev_res["total_p95"]
        cs_ms = dev_res["compute_sync_median"]

        speedup_str = f"{cpu_p50 / dev_p50:.2f}x" if dev_p50 > 0 else "N/A"
        print(
            f"{f'{s}x{s}':<12} | {cpu_p50:<9.2f} | {dev_p50:<9.2f} | {dev_p95:<9.2f} | {cs_ms:<14.2f} | {speedup_str:<9}"
        )

    print("-" * 80)
    print("Timing note: 'Dev p50/p95' includes full round-trip: H2D staging + view alloc + GPU dispatch + sync + D2H readback.")
    print("Small sizes (64x64, 256x256) are dominated by Python/framework overhead (~0.2-0.5ms).")

    # 2. Unified Memory Staging Sweep across sizes
    print("\n2. UNIFIED-MEMORY STAGING THROUGHPUT SWEEP (Framework Ingestion Rate)")
    print("-" * 80)
    print(
        f"{'Tensor Size':<12} | {'H2D p50 (ms)':<14} | {'H2D p95 (ms)':<14} | {'H2D Rate':<14} | {'D2H p50 (ms)':<14} | {'D2H Rate':<14}"
    )
    print("-" * 80)

    staging_sizes = [1, 4, 16, 64, 256]
    staging_res = run_staging_sweep(backend, staging_sizes, warmup=args.warmup, repeats=args.repeats)

    for item in staging_res:
        sz_str = f"{item['size_mb']} MB"
        h2d_tp = f"{item['h2d_rate_gb_s']:.2f} GB/s"
        d2h_tp = f"{item['d2h_rate_gb_s']:.2f} GB/s"
        print(
            f"{sz_str:<12} | {item['h2d_median_ms']:<14.2f} | {item['h2d_p95_ms']:<14.2f} | {h2d_tp:<14} | {item['d2h_median_ms']:<14.2f} | {d2h_tp:<14}"
        )

    print("-" * 80)
    print("Terminology note: Rates report framework-managed unified-memory buffer copy/ingestion speed,")
    print("NOT discrete PCIe bus bandwidth. Apple Silicon uses unified system memory.")

    # 3. Explicit Overlap Experiment
    print("\n3. EXPLICIT CONCURRENCY & OVERLAP EXPERIMENT (64MB Staging + CPU Workload + GPU Compute)")
    print("-" * 80)
    ov = run_overlap_experiment(backend, warmup=args.warmup, repeats=args.repeats)

    print(f"Exp A (CPU-only workload):                      {ov['exp_a_cpu_median_ms']:.2f} ms (p95: {ov['exp_a_cpu_p95_ms']:.2f} ms)")
    print(f"Exp B (MLX 64MB staging only):                  {ov['exp_b_stage_median_ms']:.2f} ms (p95: {ov['exp_b_stage_p95_ms']:.2f} ms)")
    print(f"Exp C (Serialized: Stage -> Sync -> CPU):       {ov['exp_c_serial_median_ms']:.2f} ms (p95: {ov['exp_c_serial_p95_ms']:.2f} ms)")
    print(f"Exp D (Background staging via stage_async()):   {ov['exp_d_bg_stage_median_ms']:.2f} ms (p95: {ov['exp_d_bg_stage_p95_ms']:.2f} ms)")
    print(f"Exp E (MLX 2048x2048 matmul compute only):      {ov['exp_e_compute_median_ms']:.2f} ms (p95: {ov['exp_e_compute_p95_ms']:.2f} ms)")
    print(f"Exp F (Staging + MLX Compute concurrent):       {ov['exp_f_stage_compute_median_ms']:.2f} ms (p95: {ov['exp_f_stage_compute_p95_ms']:.2f} ms)")
    print("-" * 80)

    # Overlap analysis
    serial_sum = ov["exp_a_cpu_median_ms"] + ov["exp_b_stage_median_ms"]
    bg_diff = ov["exp_c_serial_median_ms"] - ov["exp_d_bg_stage_median_ms"]
    print("Concurrency Analysis:")
    print(f"  * Expected Serialized Sum (A + B):            {serial_sum:.2f} ms")
    print(f"  * Observed Serialized (Exp C):                {ov['exp_c_serial_median_ms']:.2f} ms")
    print(f"  * Background Staging with CPU (Exp D):        {ov['exp_d_bg_stage_median_ms']:.2f} ms")
    print(f"  * Staging/CPU Overlap Difference (C - D):     {bg_diff:.2f} ms")
    stage_comp_sum = ov["exp_b_stage_median_ms"] + ov["exp_e_compute_median_ms"]
    print(f"  * Stage + Compute Serial Sum (B + E):         {stage_comp_sum:.2f} ms")
    print(f"  * Concurrent Stage + Compute (Exp F):         {ov['exp_f_stage_compute_median_ms']:.2f} ms")
    print("-" * 80)
    print("Semantics qualification:")
    print("  stage_async() executes framework staging inside a Python worker thread.")
    print("  This enables Python thread-level concurrency concurrent with main-thread CPU work,")
    print("  rather than autonomous non-blocking GPU DMA hardware copy engines.")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="M3C Apple Silicon Real Device Benchmark (Hardened)")
    parser.add_argument("--warmup", type=int, default=3, help="Number of warmup iterations (>= 3)")
    parser.add_argument("--repeats", type=int, default=10, help="Number of repetitions per measurement (>= 10)")
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
