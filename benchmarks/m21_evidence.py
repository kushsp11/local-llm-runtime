"""M21 — Empirical Evidence Collector for Speculative Streaming Decoding.

Evaluates:
1. Standard Autoregressive Streaming Decode (Baseline: 1 token / stream step).
2. Speculative Streaming Decode (Prompt-lookup draft proposal + sequential target verification with early-rejection exit).
3. Measures actual generated token IDs directly from execution path (not decoded string chunks).
4. Tracks accepted, rejected, bonus, and drafted tokens from SpeculativeEngine telemetry.
5. Runs paired repeated comparisons with warmups and alternating execution orders.
6. Produces reproducible empirical artifact: benchmarks/data/m21_evidence.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import statistics
import time
from typing import Any

from llmrt.execution.causal_lm import CausalLM

SMOL_PATH = Path("models/SmolLM2-135M")
LLAMA_PATH = Path("models/Llama-3.2-3B-Instruct")
EVIDENCE_PATH = Path("benchmarks/data/m21_evidence.json")


def run_paired_benchmark(
    model: CausalLM,
    model_name: str,
    prompt: str,
    max_tokens: int,
    draft_k: int = 4,
    num_trials: int = 3,
) -> dict[str, Any]:
    """Run paired, repeated benchmark alternating execution order with warmups."""
    import mlx.core as mx

    # 1. Warmup both modes to avoid graph compilation or allocation jitter
    print(f"  Warming up {model_name}...")
    _ = list(model.generate_stream(prompt, max_new_tokens=4))
    _ = list(model.generate_speculative_stream(prompt, max_new_tokens=4, draft_k=draft_k))

    trials: list[dict[str, Any]] = []
    base_tok_s_list: list[float] = []
    spec_tok_s_list: list[float] = []
    speedup_list: list[float] = []

    print(f"  Running {num_trials} paired trials (alternating order)...")
    for trial_idx in range(num_trials):
        # Alternate order: even trials run baseline first; odd trials run speculative first
        run_baseline_first = (trial_idx % 2 == 0)

        def _run_base() -> dict[str, Any]:
            t0 = time.perf_counter()
            chunks = list(model.generate_stream(prompt, max_new_tokens=max_tokens))
            elapsed = time.perf_counter() - t0
            actual_token_ids = list(model.last_generated_token_ids)
            actual_token_count = len(actual_token_ids)
            tok_s = actual_token_count / elapsed if elapsed > 0 else 0.0
            return {
                "elapsed_s": elapsed,
                "chunks_yielded": len(chunks),
                "actual_token_count": actual_token_count,
                "token_ids": actual_token_ids,
                "tok_s": tok_s,
                "text": "".join(chunks),
            }

        def _run_spec() -> dict[str, Any]:
            t0 = time.perf_counter()
            chunks = list(model.generate_speculative_stream(prompt, max_new_tokens=max_tokens, draft_k=draft_k))
            elapsed = time.perf_counter() - t0
            actual_token_ids = list(model.last_generated_token_ids)
            actual_token_count = len(actual_token_ids)
            tok_s = actual_token_count / elapsed if elapsed > 0 else 0.0
            spec_telemetry = (
                model.last_speculative_engine.telemetry.copy()
                if model.last_speculative_engine is not None
                else {}
            )
            return {
                "elapsed_s": elapsed,
                "chunks_yielded": len(chunks),
                "actual_token_count": actual_token_count,
                "token_ids": actual_token_ids,
                "tok_s": tok_s,
                "text": "".join(chunks),
                "speculative_telemetry": spec_telemetry,
            }

        if run_baseline_first:
            res_base = _run_base()
            res_spec = _run_spec()
        else:
            res_spec = _run_spec()
            res_base = _run_base()

        trial_speedup = res_spec["tok_s"] / res_base["tok_s"] if res_base["tok_s"] > 0 else 1.0

        base_tok_s_list.append(res_base["tok_s"])
        spec_tok_s_list.append(res_spec["tok_s"])
        speedup_list.append(trial_speedup)

        trials.append({
            "trial": trial_idx + 1,
            "execution_order": "baseline_first" if run_baseline_first else "speculative_first",
            "baseline": {
                "time_s": round(res_base["elapsed_s"], 4),
                "actual_tokens_generated": res_base["actual_token_count"],
                "chunks_yielded": res_base["chunks_yielded"],
                "tok_s": round(res_base["tok_s"], 2),
            },
            "speculative": {
                "time_s": round(res_spec["elapsed_s"], 4),
                "actual_tokens_generated": res_spec["actual_token_count"],
                "chunks_yielded": res_spec["chunks_yielded"],
                "tok_s": round(res_spec["tok_s"], 2),
                "telemetry": res_spec["speculative_telemetry"],
            },
            "speedup": round(trial_speedup, 3),
        })

        print(
            f"    Trial {trial_idx+1}: Baseline={res_base['actual_token_count']} tok ({res_base['chunks_yielded']} chunks, {res_base['tok_s']:.1f} tok/s) | "
            f"Speculative={res_spec['actual_token_count']} tok ({res_spec['chunks_yielded']} chunks, {res_spec['tok_s']:.1f} tok/s) -> "
            f"Speedup: {trial_speedup:.2f}x"
        )

    mean_base = statistics.mean(base_tok_s_list)
    mean_spec = statistics.mean(spec_tok_s_list)
    mean_speedup = statistics.mean(speedup_list)
    stddev_speedup = statistics.stdev(speedup_list) if len(speedup_list) > 1 else 0.0

    return {
        "model_name": model_name,
        "prompt": prompt[:80] + ("..." if len(prompt) > 80 else ""),
        "prompt_tokens_count": len(model.tokenizer.encode(prompt, add_bos=True)) if model.tokenizer else 0,
        "requested_max_tokens": max_tokens,
        "draft_k": draft_k,
        "num_trials": num_trials,
        "summary": {
            "mean_baseline_tok_s": round(mean_base, 2),
            "mean_speculative_tok_s": round(mean_spec, 2),
            "mean_speedup": round(mean_speedup, 2),
            "stddev_speedup": round(stddev_speedup, 3),
            "min_speedup": round(min(speedup_list), 2),
            "max_speedup": round(max(speedup_list), 2),
        },
        "trials": trials,
    }


def main() -> None:
    print("===================================================================")
    print("M21 — EMPIRICAL SPECULATIVE DECODING & STREAMING BENCHMARK")
    print("===================================================================")

    import mlx.core as mx

    evidence: dict[str, Any] = {
        "milestone": "M21",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "Speculative decoding with sequential candidate verification and early-rejection exit.",
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "mlx_version": getattr(mx, "__version__", "unknown"),
        },
        "benchmarks": {},
    }

    prompt = (
        "In computer science, algorithms are step-by-step procedures used for calculation, "
        "data processing, and automated reasoning tasks. An algorithm is an effective method that can "
        "be expressed within a finite amount of space and time. In computer science, algorithms are"
    )
    max_tokens = 24

    # 1. Benchmark on SmolLM2-135M
    if SMOL_PATH.exists():
        print("\n[1/2] Benchmarking SmolLM2-135M (Baseline vs Speculative)...")
        m_smol = CausalLM.from_pretrained(
            SMOL_PATH,
            device_capacity_bytes=512 * 1024**2,
            execution_mode="adaptive",
        )
        smol_res = run_paired_benchmark(
            model=m_smol,
            model_name="SmolLM2-135M",
            prompt=prompt,
            max_tokens=max_tokens,
            draft_k=4,
            num_trials=3,
        )
        evidence["benchmarks"]["smollm_benchmark"] = smol_res
        print(f"  SmolLM2 Overall: Mean Baseline={smol_res['summary']['mean_baseline_tok_s']} tok/s | "
              f"Mean Speculative={smol_res['summary']['mean_speculative_tok_s']} tok/s | "
              f"Mean Speedup={smol_res['summary']['mean_speedup']}x ± {smol_res['summary']['stddev_speedup']}")

    # 2. Benchmark on Llama 3.2 3B under 1.0 GB constrained budget with INT4 quantization
    if LLAMA_PATH.exists():
        print("\n[2/2] Benchmarking Llama-3.2-3B under 1.0 GB Budget (INT4 Quantized)...")
        m_llama = CausalLM.from_pretrained(
            LLAMA_PATH,
            device_capacity_bytes=1024 * 1024**2,
            kv_budget_bytes=4 * 1024**2,
            execution_mode="adaptive",
            quantize_weights=True,
            quant_bits=4,
        )
        llama_res = run_paired_benchmark(
            model=m_llama,
            model_name="Llama-3.2-3B-Instruct-INT4-1GB",
            prompt=prompt,
            max_tokens=12,
            draft_k=4,
            num_trials=3,
        )
        evidence["benchmarks"]["llama_benchmark_1gb"] = llama_res
        print(f"  Llama 3.2 Overall: Mean Baseline={llama_res['summary']['mean_baseline_tok_s']} tok/s | "
              f"Mean Speculative={llama_res['summary']['mean_speculative_tok_s']} tok/s | "
              f"Mean Speedup={llama_res['summary']['mean_speedup']}x ± {llama_res['summary']['stddev_speedup']}")

    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVIDENCE_PATH, "w") as f:
        json.dump(evidence, f, indent=2)
    print(f"\nSaved empirical evidence to {EVIDENCE_PATH}")
    print("===================================================================")
    print("M21 BENCHMARK COMPLETED SUCCESSFULLY")
    print("===================================================================")


if __name__ == "__main__":
    main()
