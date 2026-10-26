#!/usr/bin/env python3
"""M6 — End-to-End Autoregressive Generation Benchmark.

Measures:
1. Prompt prefill latency (p50, p95).
2. Per-token incremental decode step latency (p50, p95).
3. Total generation latency and throughput (tokens/sec).
4. Memory behavior, weight transfers, and prefetch telemetry.
5. Per-layer K/V accumulation and reuse without historical recomputation.
6. Zero CPU fallback verification.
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
    DeviceMemoryManager,
    get_apple_silicon_device_info,
    is_apple_silicon_available,
)
from llmrt.execution.causal_lm import CausalLM
from llmrt.memory.manager import MemoryManager
from llmrt.models.causal_lm_fixture import create_causal_lm_fixture
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.tokenizer.deterministic import DeterministicTokenizer


def percentile(data: list[float], pct: float) -> float:
    if not data:
        return 0.0
    sorted_d = sorted(data)
    idx = int(round((len(sorted_d) - 1) * (pct / 100.0)))
    return sorted_d[max(0, min(idx, len(sorted_d) - 1))]


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    print("=" * 80)
    print("M6 — DETERMINISTIC LOCAL RUNTIME GENERATION BENCHMARK")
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
    vocab_size = getattr(args, "vocab_size", 32)
    max_new_tokens = getattr(args, "max_new_tokens", 8)
    prompt_text = getattr(args, "prompt", "hello world test pass")
    device_budget_kb = getattr(args, "device_budget_kb", 256)
    device_budget_bytes = device_budget_kb * 1024
    enable_prefetch = getattr(args, "enable_prefetch", True)

    fixture_path = fixture_dir / f"m6_benchmark_{num_layers}l_{hidden_dim}d.safetensors"
    fixture_path, _ = create_causal_lm_fixture(
        fixture_path,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_heads=num_heads,
        vocab_size=vocab_size,
        dtype="F32",
        base_seed=42,
    )

    manifest = SafetensorsParser.parse_file(fixture_path)
    total_weight_bytes = sum(t.nbytes for t in manifest.tensors)
    tokenizer = DeterministicTokenizer()
    prompt_ids = tokenizer.encode(prompt_text, add_bos=False)
    prompt_len = len(prompt_ids)

    print(f"\nConfiguration:")
    print(f"  Layers:             {num_layers}")
    print(f"  Hidden Size:        {hidden_dim}")
    print(f"  Intermediate Size:  {intermediate_dim}")
    print(f"  Attention Heads:    {num_heads} (head_dim={head_dim})")
    print(f"  Vocab Size:         {vocab_size}")
    print(f"  Total Weight Bytes: {total_weight_bytes:,} B ({total_weight_bytes / 1024:.1f} KB)")
    print(f"  Device Budget:      {device_budget_bytes:,} B ({device_budget_kb} KB)")
    print(f"  Prompt:             '{prompt_text}' ({prompt_len} tokens: {prompt_ids})")
    print(f"  Max New Tokens:     {max_new_tokens}")
    print(f"  Prefetch Enabled:   {enable_prefetch}")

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
        model = CausalLM(
            manifest=manifest,
            memory_manager=mm,
            tokenizer=tokenizer,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            num_heads=num_heads,
            vocab_size=vocab_size,
            enable_prefetch=enable_prefetch,
        )
        model.generate(prompt_ids, max_new_tokens=max_new_tokens)
        backend.synchronize()

    # Measured runs
    prefill_latencies_ms: list[float] = []
    decode_step_latencies_ms: list[float] = []
    total_latencies_ms: list[float] = []
    tokens_per_sec_list: list[float] = []

    last_dev_mgr: DeviceMemoryManager | None = None
    last_model: CausalLM | None = None
    last_gen_ids: list[int] = []

    for rep in range(args.repeats):
        store = AsyncTensorStore(str(fixture_path))
        dev_mgr = DeviceMemoryManager(capacity_bytes=device_budget_bytes, backend=backend)
        mm = MemoryManager(
            store=store,
            ram_budget_bytes=64 * 1024 * 1024,
            manifest=manifest,
            device_manager=dev_mgr,
        )
        model = CausalLM(
            manifest=manifest,
            memory_manager=mm,
            tokenizer=tokenizer,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            num_heads=num_heads,
            vocab_size=vocab_size,
            enable_prefetch=enable_prefetch,
        )

        t_start = time.perf_counter()
        gen_ids = model.generate(prompt_ids, max_new_tokens=max_new_tokens)
        backend.synchronize()
        t_end = time.perf_counter()

        tot_ms = (t_end - t_start) * 1000.0
        total_latencies_ms.append(tot_ms)

        num_gen = len(gen_ids)
        if num_gen > 0 and tot_ms > 0:
            tokens_per_sec_list.append(num_gen / (tot_ms / 1000.0))

        prefill_latencies_ms.append(model.prefill_latency_s * 1000.0)
        if model.decode_token_count > 0:
            decode_step_latencies_ms.append((model.decode_latency_s / model.decode_token_count) * 1000.0)

        last_dev_mgr = dev_mgr
        last_model = model
        last_gen_ids = gen_ids

    prefill_p50 = percentile(prefill_latencies_ms, 50.0)
    prefill_p95 = percentile(prefill_latencies_ms, 95.0)
    decode_step_p50 = percentile(decode_step_latencies_ms, 50.0)
    decode_step_p95 = percentile(decode_step_latencies_ms, 95.0)
    total_p50 = percentile(total_latencies_ms, 50.0)
    total_p95 = percentile(total_latencies_ms, 95.0)
    tps_mean = statistics.mean(tokens_per_sec_list) if tokens_per_sec_list else 0.0

    kv_bytes = last_model.total_kv_bytes if last_model else 0
    k_projs = last_model.total_k_proj_calls if last_model else 0
    v_projs = last_model.total_v_proj_calls if last_model else 0
    dev_ops = last_model.device_ops if last_model else 0

    dm_stats = last_dev_mgr.stats() if last_dev_mgr else {}
    c_stats = dm_stats.get("cache", {})
    t_stats = dm_stats.get("transfers", {})

    transfers = t_stats.get("total_transfers", 0)
    demand_transfers = t_stats.get("demand_transfers", 0)
    prefetch_transfers = t_stats.get("prefetch_transfers", 0)
    useful_prefetches = t_stats.get("useful_prefetches", 0)
    unused_prefetches = t_stats.get("unused_prefetches", 0)
    evictions = c_stats.get("evictions", 0)
    cpu_fallbacks = backend.cpu_fallback_count

    decoded_text = tokenizer.decode(last_gen_ids)

    print("\nBenchmark Results:")
    print(f"  Generated IDs:      {last_gen_ids}")
    print(f"  Decoded Text:       '{decoded_text}'")
    print(f"  Prefill Latency:    p50={prefill_p50:.3f} ms | p95={prefill_p95:.3f} ms")
    print(f"  Decode Step:        p50={decode_step_p50:.3f} ms | p95={decode_step_p95:.3f} ms")
    print(f"  Total Latency:      p50={total_p50:.3f} ms | p95={total_p95:.3f} ms")
    print(f"  Generation Rate:    {tps_mean:.1f} tokens/sec")
    print(f"  Total KV Bytes:     {kv_bytes:,} B")
    print(f"  K Proj Calls:       {k_projs}")
    print(f"  V Proj Calls:       {v_projs}")
    print(f"  Device Ops:         {dev_ops}")
    print(f"  Transfers:          {transfers} (demand={demand_transfers}, prefetch={prefetch_transfers})")
    print(f"  Useful Prefetches:  {useful_prefetches}, Unused: {unused_prefetches}")
    print(f"  Evictions:          {evictions}")
    print(f"  CPU Fallbacks:      {cpu_fallbacks}")
    print("=" * 80)

    return {
        "layers": num_layers,
        "prompt_len": prompt_len,
        "generated_tokens": len(last_gen_ids),
        "generated_ids": last_gen_ids,
        "prefill_p50_ms": prefill_p50,
        "prefill_p95_ms": prefill_p95,
        "decode_step_p50_ms": decode_step_p50,
        "decode_step_p95_ms": decode_step_p95,
        "total_latency_p50_ms": total_p50,
        "total_latency_p95_ms": total_p95,
        "tokens_per_sec": tps_mean,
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
        "cpu_fallbacks": cpu_fallbacks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run M6 generation benchmark")
    parser.add_argument("--prompt", type=str, default="hello world test pass")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--intermediate-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--vocab-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device-budget-kb", type=int, default=256)
    parser.add_argument("--enable-prefetch", action="store_true", default=True)
    parser.add_argument("--no-prefetch", dest="enable_prefetch", action="store_false")
    parsed_args = parser.parse_args()
    run_benchmark(parsed_args)
