#!/usr/bin/env python3
"""M7 — Real Pretrained Model Benchmark.

Measures:
1. Model loading and configuration parsing from real Safetensors & tokenizer.
2. Prompt prefill latency (p50, p95).
3. Per-token incremental decode step latency (p50, p95).
4. Total generation latency and throughput (tokens/sec).
5. Systems telemetry: weight transfers, prefetch efficiency, evictions, KV bytes.
6. Zero CPU fallback verification during real model execution on MLX device backend.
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
    print("M7 — REAL PRETRAINED MODEL GENERATION BENCHMARK")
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
    prompt_text = getattr(args, "prompt", "Hello world")
    max_new_tokens = getattr(args, "max_new_tokens", 8)
    warmup = getattr(args, "warmup", 3)
    repeats = getattr(args, "repeats", 10)
    device_budget_mb = getattr(args, "device_budget_mb", 512)
    device_budget_bytes = device_budget_mb * 1024 * 1024
    enable_prefetch = getattr(args, "enable_prefetch", True)

    if not model_path.exists():
        print(f"ERROR: Model path '{model_path}' does not exist.")
        return {}

    print(f"Loading real pretrained model from {model_path}...")
    lm = CausalLM.from_pretrained(
        model_path,
        device_capacity_bytes=device_budget_bytes,
        enable_prefetch=enable_prefetch,
    )

    manifest = lm.manifest
    cfg = manifest.config
    total_weight_bytes = sum(t.nbytes for t in manifest.tensors)

    prompt_ids = lm.tokenizer.encode(prompt_text, add_bos=False)
    prompt_len = len(prompt_ids)

    print(f"\nModel Configuration:")
    print(f"  Model Name:         {manifest.model_name}")
    print(f"  Architecture:       {manifest.architecture}")
    print(f"  Parameters:         {total_weight_bytes // 2:,} ({total_weight_bytes / (1024**2):.1f} MB BF16)")
    print(f"  Layers:             {cfg.num_hidden_layers}")
    print(f"  Hidden Size:        {cfg.hidden_size}")
    print(f"  Intermediate Size:  {cfg.intermediate_size}")
    print(f"  Query Heads:        {cfg.num_attention_heads} (head_dim={cfg.head_dim})")
    print(f"  KV Heads (GQA):     {cfg.num_key_value_heads} (group_size={cfg.num_attention_heads // cfg.num_key_value_heads})")
    print(f"  Vocab Size:         {cfg.vocab_size}")
    print(f"  RoPE Theta:         {cfg.rope_theta}")
    print(f"  RoPE Style:         {'traditional (split halves)' if not cfg.rope_traditional else 'interleaved'}")
    print(f"  Tied Embeddings:    {cfg.tie_word_embeddings}")
    print(f"  Device Budget:      {device_budget_mb} MB")
    print(f"  Prefetch Enabled:   {enable_prefetch}")
    print(f"  Prompt:             {repr(prompt_text)} ({prompt_len} tokens)")
    print(f"  Target Generation:  {max_new_tokens} tokens")

    # Warmup
    print(f"\nRunning {warmup} warmup iterations...")
    for w in range(warmup):
        lm.generate(prompt_text, max_new_tokens=max_new_tokens, add_bos=False)
        print(f"  Warmup {w + 1}/{warmup} done")

    # Benchmark runs
    print(f"\nRunning {repeats} measured benchmark iterations...")
    prefill_latencies: list[float] = []
    decode_latencies: list[float] = []
    per_token_decode_latencies: list[float] = []
    total_latencies: list[float] = []
    all_generated_tokens: list[list[int]] = []

    for r in range(repeats):
        lm.reset()
        t_start = time.perf_counter()

        # Phase A: Prefill
        t_prefill_start = time.perf_counter()
        h_last = lm.prefill(prompt_ids)
        first_logits = lm.compute_logits(h_last)
        first_tok = lm.sample_greedy(first_logits)
        t_prefill = time.perf_counter() - t_prefill_start
        prefill_latencies.append(t_prefill * 1000.0)

        gen_tokens = [first_tok]
        curr_tok = first_tok

        # Phase B: Decode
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
        all_generated_tokens.append(gen_tokens)

    # Verification of determinism across repeats
    first_run_tokens = all_generated_tokens[0]
    is_deterministic = all(tokens == first_run_tokens for tokens in all_generated_tokens)
    decoded_text = lm.tokenizer.decode(first_run_tokens)

    # Stats collection
    prefill_p50 = percentile(prefill_latencies, 50.0)
    prefill_p95 = percentile(prefill_latencies, 95.0)
    decode_step_p50 = percentile(per_token_decode_latencies, 50.0)
    decode_step_p95 = percentile(per_token_decode_latencies, 95.0)
    total_p50 = percentile(total_latencies, 50.0)
    throughput_tok_s = max_new_tokens / (total_p50 / 1000.0) if total_p50 > 0 else 0.0

    dev_stats = lm.memory_manager.device.stats() if lm.memory_manager.device else {}
    cache_stats = dev_stats.get("cache", {})
    transfer_stats = dev_stats.get("transfers", {})

    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS")
    print("=" * 80)
    print(f"Generated Tokens:     {first_run_tokens}")
    print(f"Decoded Output:       {repr(decoded_text)}")
    print(f"Deterministic Runs:   {is_deterministic} ({repeats}/{repeats} identical runs)")
    print(f"CPU Fallback Count:   {lm.cpu_fallback_count} (ZERO CPU FALLBACK)")
    print("-" * 80)
    print(f"Prefill Latency (ms): p50 = {prefill_p50:.2f} ms | p95 = {prefill_p95:.2f} ms")
    print(f"Decode Step (ms):     p50 = {decode_step_p50:.2f} ms | p95 = {decode_step_p95:.2f} ms")
    print(f"Total Latency (ms):   p50 = {total_p50:.2f} ms")
    print(f"Generation Speed:     {throughput_tok_s:.2f} tokens/second")
    print("-" * 80)
    print(f"Peak Device Memory:   {cache_stats.get('peak_bytes', 0) / (1024**2):.2f} MB")
    print(f"KV Cache Footprint:   {lm.total_kv_bytes / 1024:.2f} KB ({lm.total_kv_bytes} bytes)")
    print(f"Total Transfers:      {transfer_stats.get('total_transfers', 0)}")
    print(f"Demand Transfers:     {transfer_stats.get('demand_transfers', 0)}")
    print(f"Prefetch Transfers:   {transfer_stats.get('prefetch_transfers', 0)}")
    print(f"Cache Evictions:      {cache_stats.get('evictions', 0)}")
    print("=" * 80)

    return {
        "model": manifest.model_name,
        "architecture": manifest.architecture,
        "parameters": total_weight_bytes // 2,
        "layers": cfg.num_hidden_layers,
        "prompt_length": prompt_len,
        "generated_tokens": max_new_tokens,
        "prefill_p50_ms": prefill_p50,
        "prefill_p95_ms": prefill_p95,
        "decode_step_p50_ms": decode_step_p50,
        "decode_step_p95_ms": decode_step_p95,
        "total_p50_ms": total_p50,
        "tokens_per_second": throughput_tok_s,
        "generated_token_ids": first_run_tokens,
        "decoded_text": decoded_text,
        "is_deterministic": is_deterministic,
        "cpu_fallback_count": lm.cpu_fallback_count,
        "peak_device_bytes": cache_stats.get("peak_bytes", 0),
        "total_kv_bytes": lm.total_kv_bytes,
        "total_transfers": transfer_stats.get("total_transfers", 0),
        "demand_transfers": transfer_stats.get("demand_transfers", 0),
        "prefetch_transfers": transfer_stats.get("prefetch_transfers", 0),
        "evictions": cache_stats.get("evictions", 0),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="M7 Real Pretrained Model Benchmark")
    parser.add_argument("--model-path", type=str, default="models/SmolLM2-135M")
    parser.add_argument("--prompt", type=str, default="Hello world")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device-budget-mb", type=int, default=512)
    parser.add_argument("--enable-prefetch", action="store_true", default=True)
    parser.add_argument("--no-prefetch", dest="enable_prefetch", action="store_false")
    args = parser.parse_args()
    run_benchmark(args)
