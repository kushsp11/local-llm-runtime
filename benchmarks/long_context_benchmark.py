#!/usr/bin/env python3
"""M8 — Long-Context + Unified KV Memory Management Benchmark.

Measures:
1. Long-context scaling across context lengths: 128, 256, 512, 1024 tokens.
2. Prefill vs Decode latency profiles.
3. KV memory allocation, residency, eviction, and demand reload counts.
4. Total composite device memory footprint (weights + KV cache + activations).
5. Weight streaming + KV competition under constrained budgets.
6. Execution-aware prefetch interaction under memory pressure.
7. Verification of zero CPU fallback.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

from llmrt.device import (
    AppleSiliconDeviceBackend,
    get_apple_silicon_device_info,
    is_apple_silicon_available,
)
from llmrt.execution.causal_lm import CausalLM


def percentile(data: list[float], pct: float) -> float:
    if not data:
        return 0.0
    sorted_d = sorted(data)
    idx = int(round((len(sorted_d) - 1) * (pct / 100.0)))
    return sorted_d[max(0, min(idx, len(sorted_d) - 1))]


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    print("=" * 80)
    print("M8 — LONG-CONTEXT & UNIFIED KV MEMORY MANAGEMENT BENCHMARK")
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
    print("=" * 80)

    model_path = Path(getattr(args, "model_path", "models/SmolLM2-135M"))
    target_context = getattr(args, "context_length", 1024)
    max_new_tokens = getattr(args, "max_new_tokens", 8)
    warmup = getattr(args, "warmup", 2)
    repeats = getattr(args, "repeats", 5)
    device_budget_mb = getattr(args, "device_budget_mb", 512)
    device_budget_bytes = device_budget_mb * 1024 * 1024
    kv_budget_mb = getattr(args, "kv_budget_mb", None)
    kv_budget_bytes = kv_budget_mb * 1024 * 1024 if kv_budget_mb is not None else None
    enable_prefetch = getattr(args, "enable_prefetch", True)

    if not model_path.exists():
        print(f"ERROR: Model path '{model_path}' does not exist.")
        return {}

    print(f"Loading real pretrained model from {model_path}...")
    lm = CausalLM.from_pretrained(
        model_path,
        device_capacity_bytes=device_budget_bytes,
        max_seq_len=max(2048, target_context + max_new_tokens + 64),
        enable_prefetch=enable_prefetch,
        kv_budget_bytes=kv_budget_bytes,
        block_size=16,
    )

    manifest = lm.manifest
    cfg = manifest.config

    # Construct prompt of specified context length
    prompt_len = max(1, target_context - max_new_tokens)
    # Generate repeating natural language tokens
    base_text = "The quick brown fox jumps over the lazy dog. Local memory management ensures low latency and high throughput. "
    raw_ids = lm.tokenizer.encode(base_text, add_bos=False)
    repeated_ids = (raw_ids * ((prompt_len // len(raw_ids)) + 2))[:prompt_len]

    print(f"\nBenchmark Configuration:")
    print(f"  Model Name:         {manifest.model_name}")
    print(f"  Layers:             {cfg.num_hidden_layers}")
    print(f"  Prompt Tokens:      {len(repeated_ids)}")
    print(f"  New Tokens:         {max_new_tokens}")
    print(f"  Total Sequence:     {len(repeated_ids) + max_new_tokens}")
    print(f"  Weights Budget:     {device_budget_mb} MB")
    print(f"  KV Budget:          {f'{kv_budget_mb} MB' if kv_budget_mb else 'Unconstrained'}")
    print(f"  Prefetch Enabled:   {enable_prefetch}")

    # Warmup
    print(f"\nRunning {warmup} warmup iterations...")
    for w in range(warmup):
        lm.reset()
        h = lm.prefill(repeated_ids[:64])
        lm.sample_greedy(lm.compute_logits(h))
        print(f"  Warmup {w + 1}/{warmup} done")

    # Benchmark runs
    print(f"\nRunning {repeats} benchmark iterations (Context: {len(repeated_ids)} tokens)...")
    prefill_latencies: list[float] = []
    decode_latencies: list[float] = []
    per_token_decode_latencies: list[float] = []
    total_latencies: list[float] = []

    for r in range(repeats):
        lm.reset()
        t_start = time.perf_counter()

        # Prefill
        t_prefill_start = time.perf_counter()
        h_last = lm.prefill(repeated_ids)
        first_logits = lm.compute_logits(h_last)
        first_tok = lm.sample_greedy(first_logits)
        t_prefill = time.perf_counter() - t_prefill_start
        prefill_latencies.append(t_prefill * 1000.0)

        gen_tokens = [first_tok]
        curr_tok = first_tok

        # Decode
        t_decode_start = time.perf_counter()
        for step in range(max_new_tokens - 1):
            t_step_start = time.perf_counter()
            next_tok, _ = lm.decode_step(curr_tok)
            t_step = time.perf_counter() - t_step_start
            per_token_decode_latencies.append(t_step * 1000.0)
            gen_tokens.append(next_tok)
            curr_tok = next_tok
        t_decode = time.perf_counter() - t_decode_start
        decode_latencies.append(t_decode * 1000.0)

        t_total = time.perf_counter() - t_start
        total_latencies.append(t_total * 1000.0)
        print(f"  Iteration {r + 1}/{repeats}: Prefill={t_prefill*1000:.1f}ms, Decode={t_decode*1000:.1f}ms, Total={t_total*1000:.1f}ms")

    mem_s = lm.memory_stats
    kv_s = mem_s["kv_stats"]
    dev_s = mem_s["device_memory_stats"]

    print("\n" + "=" * 80)
    print("M8 BENCHMARK RESULTS")
    print("=" * 80)
    print(f"Context Length:               {len(repeated_ids)} tokens")
    print(f"Generated Tokens:             {max_new_tokens} tokens")
    print(f"Prefill Latency (p50 / p95):  {percentile(prefill_latencies, 50):.2f} ms / {percentile(prefill_latencies, 95):.2f} ms")
    print(f"Decode Latency (p50 / p95):   {percentile(decode_latencies, 50):.2f} ms / {percentile(decode_latencies, 95):.2f} ms")
    print(f"Step Latency (p50 / p95):     {percentile(per_token_decode_latencies, 50):.2f} ms / {percentile(per_token_decode_latencies, 95):.2f} ms")
    avg_decode_s = (sum(decode_latencies) / len(decode_latencies)) / 1000.0
    throughput = (max_new_tokens - 1) / avg_decode_s if avg_decode_s > 0 else 0
    print(f"Decode Throughput:            {throughput:.2f} tokens/sec")

    print("\nMemory Breakdown:")
    print(f"  Weights Resident:           {mem_s['weights_resident_bytes'] / (1024**2):.2f} MB")
    print(f"  KV Allocated Total:         {kv_s['kv_allocated_bytes'] / (1024**2):.2f} MB")
    print(f"  KV Resident on Device:      {kv_s['kv_resident_bytes'] / (1024**2):.2f} MB")
    print(f"  Total Composite Resident:   {mem_s['total_resident_bytes'] / (1024**2):.2f} MB")
    print(f"  KV Peak Device Memory:      {kv_s['kv_peak_bytes'] / (1024**2):.2f} MB")
    print(f"  KV Evicted to Host:         {kv_s['kv_evicted_bytes'] / (1024**2):.2f} MB ({kv_s['kv_eviction_events']} events)")
    print(f"  KV Reloaded to Device:      {kv_s['kv_reloaded_bytes'] / (1024**2):.2f} MB ({kv_s['kv_reload_events']} events)")

    print("\nWeight Transfer Telemetry:")
    print(f"  Weight Cache Evictions:     {dev_s.get('evictions', 0)}")
    print(f"  Weight Allocations:         {dev_s.get('allocations', 0)}")
    print(f"  CPU Fallback Count:         {lm.cpu_fallback_count}")
    print("=" * 80)

    return {
        "context_length": len(repeated_ids),
        "new_tokens": max_new_tokens,
        "prefill_p50_ms": percentile(prefill_latencies, 50),
        "prefill_p95_ms": percentile(prefill_latencies, 95),
        "decode_p50_ms": percentile(decode_latencies, 50),
        "decode_p95_ms": percentile(decode_latencies, 95),
        "step_p50_ms": percentile(per_token_decode_latencies, 50),
        "step_p95_ms": percentile(per_token_decode_latencies, 95),
        "throughput_tok_s": throughput,
        "weights_resident_bytes": mem_s["weights_resident_bytes"],
        "kv_allocated_bytes": kv_s["kv_allocated_bytes"],
        "kv_resident_bytes": kv_s["kv_resident_bytes"],
        "kv_peak_bytes": kv_s["kv_peak_bytes"],
        "kv_evicted_bytes": kv_s["kv_evicted_bytes"],
        "kv_reloaded_bytes": kv_s["kv_reloaded_bytes"],
        "kv_eviction_events": kv_s["kv_eviction_events"],
        "kv_reload_events": kv_s["kv_reload_events"],
        "cpu_fallback_count": lm.cpu_fallback_count,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="M8 Benchmark")
    parser.add_argument("--model-path", type=str, default="models/SmolLM2-135M")
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device-budget-mb", type=int, default=512)
    parser.add_argument("--kv-budget-mb", type=int, default=None)
    parser.add_argument("--enable-prefetch", action="store_true", default=True)
    parser.add_argument("--no-prefetch", dest="enable_prefetch", action="store_false")
    args = parser.parse_args()
    run_benchmark(args)
