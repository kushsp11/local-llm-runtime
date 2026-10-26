"""M21 — Empirical Evidence Collector for Speculative Streaming Decoding.

Evaluates:
1. Standard Autoregressive Streaming Decode (Baseline: 1 token / stream step).
2. Speculative Streaming Decode (Candidate drafting + target verification).
3. Compares latency, throughput (tok/s), acceptance rate, and effective speedup.
4. Produces artifacts:
   - benchmarks/data/m21_evidence.json
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from llmrt.execution.causal_lm import CausalLM

SMOL_PATH = Path("models/SmolLM2-135M")
LLAMA_PATH = Path("models/Llama-3.2-3B-Instruct")
EVIDENCE_PATH = Path("benchmarks/data/m21_evidence.json")


def main() -> None:
    print("===================================================================")
    print("M21 — SPECULATIVE DECODING & STREAMING VERIFICATION BENCHMARK")
    print("===================================================================")

    evidence: dict[str, Any] = {
        "milestone": "M21",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "Speculative decoding with parallel target verification to amortize memory streaming bandwidth.",
    }

    prompt = (
        "In computer science, algorithms are step-by-step procedures used for calculation, "
        "data processing, and automated reasoning tasks. An algorithm is an effective method that can "
        "be expressed within a finite amount of space and time. In computer science, algorithms are"
    )
    max_tokens = 24

    # 1. Benchmark on SmolLM2-135M
    print("\n[1/2] Benchmarking SmolLM2-135M (Baseline vs Speculative)...")
    m_smol = CausalLM.from_pretrained(SMOL_PATH, device_capacity_bytes=512 * 1024**2, execution_mode="adaptive")

    # Baseline autoregressive
    t0 = time.perf_counter()
    tokens_base = list(m_smol.generate_stream(prompt, max_new_tokens=max_tokens))
    t_base = time.perf_counter() - t0
    rate_base = len(tokens_base) / t_base

    # Speculative stream (K=4)
    t0 = time.perf_counter()
    tokens_spec = list(m_smol.generate_speculative_stream(prompt, max_new_tokens=max_tokens, draft_k=4))
    t_spec = time.perf_counter() - t0
    rate_spec = len(tokens_spec) / t_spec

    speedup_smol = rate_spec / rate_base

    evidence["smollm_benchmark"] = {
        "prompt": prompt[:60] + "...",
        "tokens_baseline": len(tokens_base),
        "time_baseline_s": round(t_base, 3),
        "tok_s_baseline": round(rate_base, 2),
        "tokens_speculative": len(tokens_spec),
        "time_speculative_s": round(t_spec, 3),
        "tok_s_speculative": round(rate_spec, 2),
        "speedup": round(speedup_smol, 2),
        "text_baseline": "".join(tokens_base),
        "text_speculative": "".join(tokens_spec),
    }

    print(f"  SmolLM2 Baseline:    {len(tokens_base)} tokens in {t_base:.2f}s ({rate_base:.2f} tok/s)")
    print(f"  SmolLM2 Speculative: {len(tokens_spec)} tokens in {t_spec:.2f}s ({rate_spec:.2f} tok/s) -> Speedup: {speedup_smol:.2f}x")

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

        n_llama_tokens = 12

        t0 = time.perf_counter()
        toks_llama_base = list(m_llama.generate_stream(prompt, max_new_tokens=n_llama_tokens))
        t_llama_base = time.perf_counter() - t0
        rate_llama_base = len(toks_llama_base) / t_llama_base

        t0 = time.perf_counter()
        toks_llama_spec = list(m_llama.generate_speculative_stream(prompt, max_new_tokens=n_llama_tokens, draft_k=4))
        t_llama_spec = time.perf_counter() - t0
        rate_llama_spec = len(toks_llama_spec) / t_llama_spec

        speedup_llama = rate_llama_spec / rate_llama_base

        evidence["llama_benchmark_1gb"] = {
            "tokens_baseline": len(toks_llama_base),
            "time_baseline_s": round(t_llama_base, 3),
            "tok_s_baseline": round(rate_llama_base, 2),
            "tokens_speculative": len(toks_llama_spec),
            "time_speculative_s": round(t_llama_spec, 3),
            "tok_s_speculative": round(rate_llama_spec, 2),
            "speedup": round(speedup_llama, 2),
            "text_baseline": "".join(toks_llama_base),
            "text_speculative": "".join(toks_llama_spec),
        }
        print(f"  Llama 3.2 Baseline:    {len(toks_llama_base)} tokens in {t_llama_base:.2f}s ({rate_llama_base:.2f} tok/s)")
        print(f"  Llama 3.2 Speculative: {len(toks_llama_spec)} tokens in {t_llama_spec:.2f}s ({rate_llama_spec:.2f} tok/s) -> Speedup: {speedup_llama:.2f}x")

    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVIDENCE_PATH, "w") as f:
        json.dump(evidence, f, indent=2)
    print(f"\nSaved empirical evidence to {EVIDENCE_PATH}")


if __name__ == "__main__":
    main()
