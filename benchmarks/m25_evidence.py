"""Milestone M25 — Infinite-Context Streaming with Attention Sinks Benchmark.

Measures:
1. Theoretical KV Cache Working-Set Capacity Model (Unbounded linear scaling vs StreamingLLM constant memory).
2. Real-model streaming on SmolLM2-135M measuring:
   - Actual generated token IDs inside execution path (not stream text chunks)
   - Runtime peak allocator memory via mx.get_peak_memory()
   - Attention sink & sliding window eviction telemetry (tokens seen vs evicted)
3. Bit-exact attention sink token preservation across streaming iterations.
4. Produces empirical artifact: benchmarks/data/m25_evidence.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import platform
import time
from typing import Any

from llmrt.device import is_apple_silicon_available
from llmrt.execution.causal_lm import CausalLM
from llmrt.execution.kv_cache import KVCache

EVIDENCE_PATH = Path("benchmarks/data/m25_evidence.json")


def main() -> None:
    print("===================================================================")
    print("M25 — INFINITE-CONTEXT STREAMING WITH ATTENTION SINKS BENCHMARK")
    print("===================================================================")

    if not is_apple_silicon_available():
        print("Error: Apple Silicon MLX backend required.")
        return

    import mlx.core as mx

    evidence: dict[str, Any] = {
        "milestone": "M25",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "Infinite-Context Streaming with StreamingLLM Attention Sinks & Sliding Window Paging",
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "mlx_version": getattr(mx, "__version__", "unknown"),
        },
        "benchmarks": {},
    }

    # 1. Theoretical KV Cache Capacity Model (Disambiguated from empirical measurements)
    print("\n[1/3] Theoretical KV Cache Memory Scaling Model (Arithmetic Estimate)...")
    num_heads = 32
    head_dim = 128
    sink_tokens = 4
    window_size = 256
    token_steps = [256, 512, 1024, 2048, 4096, 8192]

    theoretical_scaling = []
    elem_bytes = 2  # float16

    for total_tokens in token_steps:
        unbounded_bytes = 2 * num_heads * total_tokens * head_dim * elem_bytes
        bounded_tokens = min(total_tokens, sink_tokens + window_size)
        bounded_bytes = 2 * num_heads * bounded_tokens * head_dim * elem_bytes
        ratio = unbounded_bytes / bounded_bytes

        print(
            f"  Tokens {total_tokens:5d}: Estimated Unbounded = {unbounded_bytes / (1024*1024):6.2f} MB | "
            f"Estimated Sink Window = {bounded_bytes / (1024*1024):5.2f} MB | "
            f"Estimated Savings = {ratio:5.1f}x"
        )

        theoretical_scaling.append({
            "total_tokens": total_tokens,
            "estimated_unbounded_kv_mb": round(unbounded_bytes / (1024 * 1024), 2),
            "estimated_streaming_sink_kv_mb": round(bounded_bytes / (1024 * 1024), 2),
            "estimated_memory_reduction_factor": round(ratio, 1),
        })

    evidence["benchmarks"]["theoretical_kv_capacity_model"] = {
        "type": "arithmetic_capacity_model",
        "formula": "2 * num_heads * tokens * head_dim * sizeof(fp16)",
        "num_heads": num_heads,
        "head_dim": head_dim,
        "sink_tokens": sink_tokens,
        "window_size": window_size,
        "scaling_steps": theoretical_scaling,
    }

    # 2. Real Model Streaming on SmolLM2-135M with Empirical Memory & Exact Token Measurement
    model_path = Path("models/SmolLM2-135M")
    if model_path.exists():
        print("\n[2/3] Benchmarking Real Model Infinite Streaming & Eviction Dynamics...")
        model = CausalLM.from_pretrained(
            str(model_path),
            device_capacity_bytes=512 * 1024 * 1024,
            backend_mode="runtime_mlx",
            execution_mode="segmented",
            max_seq_len=64,
            enable_attention_sink=True,
            sink_tokens=4,
            sliding_window_size=32,
        )

        prompt = "Artificial intelligence systems running on edge devices require memory-efficient inference algorithms."
        gen_count = 128

        # Warmup run
        _ = list(model.generate_stream(prompt, max_new_tokens=4))

        # Timed and memory-monitored generation
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        generated_chunks = list(model.generate_stream(prompt, max_new_tokens=gen_count))
        elapsed = time.perf_counter() - t0
        measured_peak_memory_bytes = mx.get_peak_memory()

        actual_token_ids = list(model.last_generated_token_ids)
        actual_token_count = len(actual_token_ids)
        chunks_count = len(generated_chunks)
        tok_s = actual_token_count / elapsed if elapsed > 0 else 0.0

        kv_layer0 = model.kv_caches[0]
        assert kv_layer0 is not None

        print(f"  Generated {actual_token_count} actual tokens ({chunks_count} stream chunks) in {elapsed:.2f}s ({tok_s:.2f} tok/s)")
        print(f"  Measured Peak Memory:            {measured_peak_memory_bytes / (1024 * 1024):.2f} MB")
        print(f"  Layer 0 KV Cache Tokens Retained: {kv_layer0.seq_len} (Budget: {4 + 32})")
        print(f"  Layer 0 Total Tokens Processed:   {kv_layer0.total_tokens_seen}")
        print(f"  Layer 0 Tokens Evicted:           {kv_layer0.tokens_evicted}")

        evidence["benchmarks"]["real_model_streaming"] = {
            "type": "empirical_measurement",
            "model": "SmolLM2-135M",
            "prompt_length_tokens": len(model.tokenizer.encode(prompt, add_bos=True)) if model.tokenizer else 0,
            "actual_tokens_generated": actual_token_count,
            "chunks_yielded": chunks_count,
            "elapsed_seconds": round(elapsed, 3),
            "tokens_per_second": round(tok_s, 2),
            "measured_peak_memory_mb": round(measured_peak_memory_bytes / (1024 * 1024), 2),
            "kv_cache_retained_tokens": kv_layer0.seq_len,
            "total_tokens_seen": kv_layer0.total_tokens_seen,
            "total_tokens_evicted": kv_layer0.tokens_evicted,
        }

    # 3. Bit-Exact Attention Sink Fidelity Verification
    print("\n[3/3] Verifying 100% Bit-Exact Preservation of Attention Sink Tensors...")
    cache = KVCache(
        num_heads=4,
        head_dim=32,
        max_seq_len=32,
        enable_attention_sink=True,
        sink_tokens=4,
        sliding_window_size=16,
    )

    sink_k = mx.random.normal((4, 4, 32))
    sink_v = mx.random.normal((4, 4, 32))
    cache.append(sink_k, sink_v)

    # Append 500 tokens
    for i in range(500):
        dummy_k = mx.full((4, 1, 32), float(i))
        dummy_v = mx.full((4, 1, 32), float(i))
        cache.append(dummy_k, dummy_v)

    k_final, v_final = cache.get()
    sink_k_preserved = mx.array_equal(k_final[:, :4, :], sink_k)
    sink_v_preserved = mx.array_equal(v_final[:, :4, :], sink_v)

    print(f"  Sink K Preserved (500 steps): {bool(sink_k_preserved)}")
    print(f"  Sink V Preserved (500 steps): {bool(sink_v_preserved)}")
    assert sink_k_preserved and sink_v_preserved

    evidence["benchmarks"]["sink_fidelity"] = {
        "type": "simulation_verification",
        "steps_simulated": 500,
        "sink_tokens": 4,
        "sliding_window": 16,
        "bit_exact_k": bool(sink_k_preserved),
        "bit_exact_v": bool(sink_v_preserved),
    }

    # Save evidence
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVIDENCE_PATH, "w") as f:
        json.dump(evidence, f, indent=2)

    print(f"\nSaved empirical evidence to {EVIDENCE_PATH}")
    print("===================================================================")
    print("M25 BENCHMARK COMPLETED SUCCESSFULLY")
    print("===================================================================")


if __name__ == "__main__":
    main()
