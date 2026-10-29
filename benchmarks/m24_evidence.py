"""Milestone M24 — Tiled Online Softmax Empirical Evidence Benchmark.

Measures:
1. Measured Peak Memory Allocation: Materialized Attention Baseline vs Tiled Online Softmax via mx.get_peak_memory().
2. Theoretical Attention Matrix Working-Set estimate vs Measured Total Peak Memory.
3. Compute latency across context lengths (1k -> 32k) and batched prefill chunk sizes.
4. Numerical output fidelity (max absolute difference vs materialized baseline).
5. Produces empirical artifact: benchmarks/data/m24_evidence.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import time
from typing import Any

from llmrt.device import is_apple_silicon_available
from llmrt.execution.tiled_attention import (
    TiledAttentionStats,
    tiled_online_softmax_attention,
)

EVIDENCE_PATH = Path("benchmarks/data/m24_evidence.json")


def materialized_attention_reference(
    q: Any, k: Any, v: Any, scale: float, is_causal: bool = False, offset: int = 0
) -> Any:
    """Standard materialized full attention matrix baseline in MLX."""
    import mlx.core as mx

    scores = (q @ k.swapaxes(-1, -2)) * scale
    if is_causal:
        s_q = q.shape[2]
        s_kv = k.shape[2]
        # Build causal mask where q_pos < kv_pos is masked out
        q_indices = mx.arange(s_q)[:, None] + offset
        kv_indices = mx.arange(s_kv)[None, :]
        mask = q_indices < kv_indices
        scores = mx.where(mask, float("-inf"), scores)
    weights = mx.softmax(scores, axis=-1)
    return weights @ v


def main() -> None:
    print("===================================================================")
    print("M24 — TILED ONLINE SOFTMAX EMPIRICAL MEMORY & LATENCY BENCHMARK")
    print("===================================================================")

    if not is_apple_silicon_available():
        print("Error: Apple Silicon MLX backend required.")
        return

    import mlx.core as mx

    evidence: dict[str, Any] = {
        "milestone": "M24",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "mlx_version": getattr(mx, "__version__", "unknown"),
        },
        "description": "Empirical comparison of Materialized vs Tiled Online Softmax Attention",
        "benchmarks": {
            "context_scaling_sweep": [],
            "prefill_chunk_sweep": [],
        },
    }

    head_dim = 64
    num_heads = 8
    batch_size = 1
    tile_size = 256
    scale = 1.0 / math.sqrt(head_dim)

    # 1. Single-Token Decode Sweeps across Context Lengths (1k -> 32k)
    print("\n[1/2] Benchmarking Single-Token Decode across Context Lengths (1k -> 32k)...")
    context_lengths = [1024, 4096, 8192, 16384, 32768]

    for s_kv in context_lengths:
        q = mx.random.normal((batch_size, num_heads, 1, head_dim))
        k = mx.random.normal((batch_size, num_heads, s_kv, head_dim))
        v = mx.random.normal((batch_size, num_heads, s_kv, head_dim))
        mx.eval(q, k, v)

        # 1. Output fidelity verification
        out_mat = materialized_attention_reference(q, k, v, scale=scale, is_causal=False)
        out_tiled = tiled_online_softmax_attention(q, k, v, scale=scale, tile_size=tile_size, is_causal=False)
        mx.eval(out_mat, out_tiled)
        max_diff = float(mx.max(mx.abs(out_mat - out_tiled)))
        del out_mat, out_tiled
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        # 2. Baseline: Materialized Attention (measured peak memory in isolation)
        mx.reset_peak_memory()
        out_mat = materialized_attention_reference(q, k, v, scale=scale, is_causal=False)
        mx.eval(out_mat)
        measured_peak_mat = mx.get_peak_memory()
        del out_mat
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        # 3. Tiled Attention: Latency measurement
        _ = tiled_online_softmax_attention(q, k, v, scale=scale, tile_size=tile_size, is_causal=False)
        stats = TiledAttentionStats(tile_size=tile_size)
        iters = 5
        t0 = time.perf_counter()
        for _ in range(iters):
            out_bench = tiled_online_softmax_attention(
                q, k, v, scale=scale, tile_size=tile_size, is_causal=False, stats=stats
            )
            mx.eval(out_bench)
        t_elapsed = (time.perf_counter() - t0) / iters
        del out_bench
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        # 4. Tiled Attention: Peak memory measurement in isolation (without live reference outputs)
        mx.reset_peak_memory()
        out_tiled = tiled_online_softmax_attention(
            q, k, v, scale=scale, tile_size=tile_size, is_causal=False
        )
        mx.eval(out_tiled)
        measured_peak_tiled = mx.get_peak_memory()
        del out_tiled
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        # Theoretical working set of the attention matrix alone
        elem_bytes = 4  # float32 in MLX
        theo_mat_matrix_bytes = batch_size * num_heads * 1 * s_kv * elem_bytes
        theo_tiled_buffer_bytes = batch_size * num_heads * 1 * min(tile_size, s_kv) * elem_bytes
        theo_matrix_reduction = theo_mat_matrix_bytes / theo_tiled_buffer_bytes
        measured_peak_ratio = measured_peak_mat / max(1, measured_peak_tiled)

        print(
            f"  Context {s_kv:5d}: Latency={t_elapsed*1000:5.2f}ms | "
            f"Measured Peak: Mat={measured_peak_mat/1024:6.1f}KB, Tiled={measured_peak_tiled/1024:6.1f}KB ({measured_peak_ratio:.2f}x) | "
            f"Theoretical Matrix Reduction={theo_matrix_reduction:5.1f}x | MaxDiff={max_diff:.1e}"
        )

        evidence["benchmarks"]["context_scaling_sweep"].append({
            "context_length": s_kv,
            "query_tokens": 1,
            "tile_size": tile_size,
            "latency_ms": round(t_elapsed * 1000, 3),
            "measured_peak_materialized_bytes": measured_peak_mat,
            "measured_peak_tiled_bytes": measured_peak_tiled,
            "measured_peak_reduction_ratio": round(measured_peak_ratio, 2),
            "theoretical_matrix_bytes": theo_mat_matrix_bytes,
            "theoretical_tiled_buffer_bytes": theo_tiled_buffer_bytes,
            "theoretical_matrix_reduction_factor": round(theo_matrix_reduction, 1),
            "max_absolute_error": max_diff,
        })

    # 2. Batched Prefill Chunk Sweeps across 32,768 Context
    print("\n[2/2] Benchmarking Batched Prefill Chunks across 32,768 Context...")
    chunk_sizes = [64, 128, 256, 512]
    s_kv_total = 32768

    for s_q in chunk_sizes:
        q = mx.random.normal((batch_size, num_heads, s_q, head_dim))
        k = mx.random.normal((batch_size, num_heads, s_kv_total, head_dim))
        v = mx.random.normal((batch_size, num_heads, s_kv_total, head_dim))
        mx.eval(q, k, v)

        # 1. Output fidelity verification
        out_mat = materialized_attention_reference(
            q, k, v, scale=scale, is_causal=True, offset=s_kv_total - s_q
        )
        out_tiled = tiled_online_softmax_attention(
            q, k, v, scale=scale, tile_size=tile_size, is_causal=True, offset=s_kv_total - s_q
        )
        mx.eval(out_mat, out_tiled)
        max_diff = float(mx.max(mx.abs(out_mat - out_tiled)))
        del out_mat, out_tiled
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        # 2. Baseline: Materialized Attention (measured peak memory in isolation)
        mx.reset_peak_memory()
        out_mat = materialized_attention_reference(
            q, k, v, scale=scale, is_causal=True, offset=s_kv_total - s_q
        )
        mx.eval(out_mat)
        measured_peak_mat = mx.get_peak_memory()
        del out_mat
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        # 3. Tiled Attention: Latency measurement
        iters = 3
        t0 = time.perf_counter()
        for _ in range(iters):
            out_bench = tiled_online_softmax_attention(
                q, k, v, scale=scale, tile_size=tile_size, is_causal=True, offset=s_kv_total - s_q
            )
            mx.eval(out_bench)
        t_elapsed = (time.perf_counter() - t0) / iters
        del out_bench
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        # 4. Tiled Attention: Peak memory measurement in isolation (without live reference outputs)
        mx.reset_peak_memory()
        out_tiled = tiled_online_softmax_attention(
            q, k, v, scale=scale, tile_size=tile_size, is_causal=True, offset=s_kv_total - s_q
        )
        mx.eval(out_tiled)
        measured_peak_tiled = mx.get_peak_memory()
        del out_tiled
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        elem_bytes = 4
        theo_mat_matrix_bytes = batch_size * num_heads * s_q * s_kv_total * elem_bytes
        theo_tiled_buffer_bytes = batch_size * num_heads * s_q * min(tile_size, s_kv_total) * elem_bytes
        theo_matrix_reduction = theo_mat_matrix_bytes / theo_tiled_buffer_bytes
        measured_peak_ratio = measured_peak_mat / max(1, measured_peak_tiled)

        print(
            f"  Prefill S_q={s_q:3d}: Latency={t_elapsed*1000:6.2f}ms | "
            f"Measured Peak: Mat={measured_peak_mat/(1024**2):6.2f}MB, Tiled={measured_peak_tiled/(1024**2):6.2f}MB ({measured_peak_ratio:.2f}x) | "
            f"Theoretical Matrix Reduction={theo_matrix_reduction:5.1f}x | MaxDiff={max_diff:.1e}"
        )

        evidence["benchmarks"]["prefill_chunk_sweep"].append({
            "chunk_size": s_q,
            "context_length": s_kv_total,
            "tile_size": tile_size,
            "latency_ms": round(t_elapsed * 1000, 2),
            "measured_peak_materialized_mb": round(measured_peak_mat / (1024 * 1024), 2),
            "measured_peak_tiled_mb": round(measured_peak_tiled / (1024 * 1024), 2),
            "measured_peak_reduction_ratio": round(measured_peak_ratio, 2),
            "theoretical_attention_matrix_mb": round(theo_mat_matrix_bytes / (1024 * 1024), 2),
            "theoretical_tiled_buffer_mb": round(theo_tiled_buffer_bytes / (1024 * 1024), 2),
            "theoretical_matrix_reduction_factor": round(theo_matrix_reduction, 1),
            "max_absolute_error": max_diff,
        })

    # Save evidence
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVIDENCE_PATH, "w") as f:
        json.dump(evidence, f, indent=2)

    print(f"\nSaved empirical evidence to {EVIDENCE_PATH}")
    print("===================================================================")
    print("M24 BENCHMARK COMPLETED SUCCESSFULLY")
    print("===================================================================")


if __name__ == "__main__":
    main()
