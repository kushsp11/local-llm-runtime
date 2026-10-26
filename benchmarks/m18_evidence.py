"""M18 — Empirical Evidence Collector for Adaptive Headroom-Aware Pipeline Scheduling.

Evaluates:
1. Dynamic Headroom Telemetry across budgets:
   - Llama 3.2 3B: 1 GB, 1.5 GB, 2 GB, 4 GB
   - SmolLM2-135M: 256 MB, 512 MB, 1 GB
2. Primary Systems Breakthrough Experiment: 1 GB Weight + 1 MB KV Dual Pressure:
   - Mode C: Segmented execution
   - Mode E_forced: M17 Forced Pipelined (re-verifying the thrashing failure mode)
   - Mode E_adaptive: M18 Adaptive Headroom Pipelining (proving elimination of the 32% regression)
3. Secondary Systems Experiment: 2 GB Weight + 4 MB KV Dual Pressure:
   - Segmented vs Adaptive Pipelining (proving automatic activation of double buffering when headroom >= 2x layer)
4. Control Model: SmolLM2-135M:
   - Segmented vs Adaptive Pipelining in 512 MB
5. Produces artifacts:
   - benchmarks/data/m18_evidence.json
   - benchmarks/data/m18_trace.json
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any
import numpy as np

from llmrt.execution.causal_lm import CausalLM

LLAMA_PATH = "models/Llama-3.2-3B-Instruct"
SMOLLM_PATH = "models/SmolLM2-135M"
PURE_REF_PATH = Path("benchmarks/data/m165_pure_mlx_reference.json")
EVIDENCE_PATH = Path("benchmarks/data/m18_evidence.json")
TRACE_PATH = Path("benchmarks/data/m18_trace.json")


def main():
    print("===================================================================")
    print("M18 — ADAPTIVE HEADROOM-AWARE PIPELINE SCHEDULING BENCHMARK")
    print("===================================================================")

    with open(PURE_REF_PATH) as f:
        pure_ref = json.load(f)

    prompt = pure_ref["prompt"]
    prompt_tokens = pure_ref["prompt_tokens"]
    ref_tokens = pure_ref["generated_tokens"]

    evidence: dict[str, Any] = {
        "milestone": "M18",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hypothesis": (
            "Adaptive headroom telemetry prevents memory thrashing when streamable headroom < 2x layer working set, "
            "eliminating the M17 1GB performance regression while maintaining full double-buffered speedup when headroom >= 2x layer."
        ),
    }

    # ------------------------------------------------------------------
    # 1. Telemetry Matrix across Memory Budgets
    # ------------------------------------------------------------------
    print("\n[1/4] Collecting Headroom Telemetry across Budgets...")
    telemetry_matrix = {}
    budgets = [
        ("llama_1gb", LLAMA_PATH, 1024 * 1024**2, 1024 * 1024),
        ("llama_1_5gb", LLAMA_PATH, int(1.5 * 1024**3), 2 * 1024**2),
        ("llama_2gb", LLAMA_PATH, 2 * 1024**3, 4 * 1024**2),
        ("llama_4gb", LLAMA_PATH, 4 * 1024**3, 8 * 1024**2),
        ("smollm_256mb", SMOLLM_PATH, 256 * 1024**2, 512 * 1024),
        ("smollm_512mb", SMOLLM_PATH, 512 * 1024**2, 1024 * 1024),
    ]
    for name, path, cap, kv_cap in budgets:
        m = CausalLM.from_pretrained(
            path,
            device_capacity_bytes=cap,
            kv_budget_bytes=kv_cap,
            backend_mode="runtime_mlx",
            execution_mode="adaptive",
            enable_prefetch=True,
            prefetch_lookahead=1,
        )
        ps = m.multi_layer_decoder.pipeline_scheduler
        if ps is not None:
            telemetry_matrix[name] = ps.headroom_telemetry.to_dict()
    evidence["telemetry_matrix"] = telemetry_matrix
    print("Telemetry Matrix:", json.dumps(telemetry_matrix, indent=2))

    # ------------------------------------------------------------------
    # 2. Primary Systems Breakthrough Experiment: 1 GB Weight + 1 MB KV
    # ------------------------------------------------------------------
    print("\n[2/4] Primary Experiment: 1 GB Weight + 1 MB KV Dual Pressure...")
    # Mode C: Segmented
    print("  Evaluating Mode C: Segmented...")
    m_1gb_c = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=1024 * 1024**2,
        kv_budget_bytes=1024 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
        enable_prefetch=False,
    )
    t0 = time.perf_counter()
    gen_1gb_c = m_1gb_c.generate(prompt_tokens, max_new_tokens=8, add_bos=False)
    t_1gb_c = (time.perf_counter() - t0) * 1000.0

    # Mode E_forced: M17 Forced Pipelined (thrashing mode)
    print("  Evaluating Mode E_forced: M17 Forced Pipelined...")
    m_1gb_forced = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=1024 * 1024**2,
        kv_budget_bytes=1024 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="pipelined",
        enable_prefetch=True,
        prefetch_lookahead=1,
    )
    t0 = time.perf_counter()
    gen_1gb_forced = m_1gb_forced.generate(prompt_tokens, max_new_tokens=8, add_bos=False)
    t_1gb_forced = (time.perf_counter() - t0) * 1000.0
    ps_1gb_forced = m_1gb_forced.multi_layer_decoder.pipeline_scheduler

    # Mode E_adaptive: M18 Adaptive Pipelined (safe zero-thrash mode)
    print("  Evaluating Mode E_adaptive: M18 Adaptive Pipelined...")
    m_1gb_adaptive = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=1024 * 1024**2,
        kv_budget_bytes=1024 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="adaptive",
        enable_prefetch=True,
        prefetch_lookahead=1,
    )
    t0 = time.perf_counter()
    gen_1gb_adaptive = m_1gb_adaptive.generate(prompt_tokens, max_new_tokens=8, add_bos=False)
    t_1gb_adaptive = (time.perf_counter() - t0) * 1000.0
    ps_1gb_adaptive = m_1gb_adaptive.multi_layer_decoder.pipeline_scheduler

    evidence["primary_experiment_1gb_weight_1mb_kv"] = {
        "segmented": {
            "latency_ms": t_1gb_c,
            "tokens": gen_1gb_c,
            "evictions": m_1gb_c.memory_stats.get("device_memory_stats", {}).get("eviction_count", 0),
        },
        "m17_forced_pipelined": {
            "latency_ms": t_1gb_forced,
            "tokens": gen_1gb_forced,
            "wait_ms": ps_1gb_forced.stats.get("total_prefetch_wait_ms", 0.0) if ps_1gb_forced else 0.0,
            "evictions": ps_1gb_forced.stats.get("evictions", 0) if ps_1gb_forced else 0,
            "reloads": ps_1gb_forced.stats.get("reloads", 0) if ps_1gb_forced else 0,
        },
        "m18_adaptive_pipelined": {
            "latency_ms": t_1gb_adaptive,
            "tokens": gen_1gb_adaptive,
            "wait_ms": ps_1gb_adaptive.stats.get("total_prefetch_wait_ms", 0.0) if ps_1gb_adaptive else 0.0,
            "evictions": ps_1gb_adaptive.stats.get("evictions", 0) if ps_1gb_adaptive else 0,
            "reloads": ps_1gb_adaptive.stats.get("reloads", 0) if ps_1gb_adaptive else 0,
            "deferred_prefetches": ps_1gb_adaptive.stats.get("deferred_prefetches", 0) if ps_1gb_adaptive else 0,
            "effective_mode": ps_1gb_adaptive.headroom_telemetry.effective_mode if ps_1gb_adaptive else None,
        },
        "speedup_adaptive_vs_forced_pipelined": t_1gb_forced / t_1gb_adaptive if t_1gb_adaptive > 0 else 1.0,
        "speedup_adaptive_vs_segmented": t_1gb_c / t_1gb_adaptive if t_1gb_adaptive > 0 else 1.0,
        "agreement": gen_1gb_c == gen_1gb_forced == gen_1gb_adaptive == ref_tokens,
    }
    print("Primary Experiment Results:", json.dumps(evidence["primary_experiment_1gb_weight_1mb_kv"], indent=2))

    # ------------------------------------------------------------------
    # 3. Secondary Systems Experiment: 2 GB Weight + 4 MB KV Dual Pressure
    # ------------------------------------------------------------------
    print("\n[3/4] Secondary Experiment: 2 GB Weight + 4 MB KV Dual Pressure...")
    m_2gb_c = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=2 * 1024**3,
        kv_budget_bytes=4 * 1024**2,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
        enable_prefetch=False,
    )
    t0 = time.perf_counter()
    gen_2gb_c = m_2gb_c.generate(prompt_tokens, max_new_tokens=8, add_bos=False)
    t_2gb_c = (time.perf_counter() - t0) * 1000.0

    m_2gb_adaptive = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=2 * 1024**3,
        kv_budget_bytes=4 * 1024**2,
        backend_mode="runtime_mlx",
        execution_mode="adaptive",
        enable_prefetch=True,
        prefetch_lookahead=1,
    )
    t0 = time.perf_counter()
    gen_2gb_adaptive = m_2gb_adaptive.generate(prompt_tokens, max_new_tokens=8, add_bos=False)
    t_2gb_adaptive = (time.perf_counter() - t0) * 1000.0
    ps_2gb_adaptive = m_2gb_adaptive.multi_layer_decoder.pipeline_scheduler

    evidence["secondary_experiment_2gb_weight_4mb_kv"] = {
        "segmented_ms": t_2gb_c,
        "adaptive_pipelined_ms": t_2gb_adaptive,
        "wait_ms": ps_2gb_adaptive.stats.get("total_prefetch_wait_ms", 0.0) if ps_2gb_adaptive else 0.0,
        "effective_mode": ps_2gb_adaptive.headroom_telemetry.effective_mode if ps_2gb_adaptive else None,
        "speedup_vs_segmented": t_2gb_c / t_2gb_adaptive if t_2gb_adaptive > 0 else 1.0,
        "agreement": gen_2gb_c == gen_2gb_adaptive == ref_tokens,
    }
    print("Secondary Experiment Results:", json.dumps(evidence["secondary_experiment_2gb_weight_4mb_kv"], indent=2))

    # ------------------------------------------------------------------
    # 4. Control Model (SmolLM2-135M) Verification
    # ------------------------------------------------------------------
    print("\n[4/4] Evaluating Control Model (SmolLM2-135M)...")
    m_smol_seg = CausalLM.from_pretrained(
        SMOLLM_PATH,
        device_capacity_bytes=512 * 1024**2,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
        enable_prefetch=False,
    )
    t0 = time.perf_counter()
    gen_smol_seg = m_smol_seg.generate([0, 1, 2, 3], max_new_tokens=4, add_bos=False)
    t_smol_seg = (time.perf_counter() - t0) * 1000.0

    m_smol_adaptive = CausalLM.from_pretrained(
        SMOLLM_PATH,
        device_capacity_bytes=512 * 1024**2,
        backend_mode="runtime_mlx",
        execution_mode="adaptive",
        enable_prefetch=True,
        prefetch_lookahead=1,
    )
    t0 = time.perf_counter()
    gen_smol_adaptive = m_smol_adaptive.generate([0, 1, 2, 3], max_new_tokens=4, add_bos=False)
    t_smol_adaptive = (time.perf_counter() - t0) * 1000.0
    ps_smol_adaptive = m_smol_adaptive.multi_layer_decoder.pipeline_scheduler

    evidence["control_model_smollm2"] = {
        "segmented_ms": t_smol_seg,
        "adaptive_pipelined_ms": t_smol_adaptive,
        "speedup": t_smol_seg / t_smol_adaptive if t_smol_adaptive > 0 else 1.0,
        "tokens_agree": gen_smol_seg == gen_smol_adaptive,
        "effective_mode": ps_smol_adaptive.headroom_telemetry.effective_mode if ps_smol_adaptive else None,
    }
    print("Control Model Results:", json.dumps(evidence["control_model_smollm2"], indent=2))

    # Save evidence
    with open(EVIDENCE_PATH, "w") as f:
        json.dump(evidence, f, indent=2)
    print(f"\nSaved empirical evidence to {EVIDENCE_PATH}")

    # Save sample traces from primary experiment
    if ps_1gb_adaptive is not None and ps_1gb_adaptive.traces:
        with open(TRACE_PATH, "w") as f:
            json.dump([t.to_dict() for t in ps_1gb_adaptive.traces], f, indent=2)
        print(f"Saved traces to {TRACE_PATH}")


if __name__ == "__main__":
    main()
