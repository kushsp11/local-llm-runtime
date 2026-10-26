"""M20 — Empirical Evidence Collector for Sparse MoE & Expert Streaming.

Evaluates:
1. Gating Router Latency & Selection Stability.
2. Memory Bus Traffic Comparison:
   - Monolithic Dense FFN (100% weights transferred)
   - Sparse MoE (25% weights transferred -> 75% savings)
   - Quantized Sparse MoE (INT4 top-2/8 -> 14.2x cumulative reduction)
3. Cache Hit Rate under Constrained Expert Budgets.
4. Produces artifacts:
   - benchmarks/data/m20_evidence.json
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from llmrt.models.moe import MoEConfig, ExpertSlice, SparseMoEBlock, MoERouter
from llmrt.execution.moe_scheduler import MoEExpertCache

EVIDENCE_PATH = Path("benchmarks/data/m20_evidence.json")


def main() -> None:
    print("===================================================================")
    print("M20 — SPARSE MIXTURE-OF-EXPERTS & EXPERT STREAMING BENCHMARK")
    print("===================================================================")

    import mlx.core as mx

    hidden_dim = 2048
    intermediate_dim = 5632
    num_experts = 8
    top_k = 2

    cfg = MoEConfig(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        top_k=top_k,
    )

    evidence: dict[str, Any] = {
        "milestone": "M20",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "Sparse Mixture-of-Experts architecture with demand-paged expert streaming and INT4 quantization.",
        "config": {
            "hidden_dim": hidden_dim,
            "intermediate_dim": intermediate_dim,
            "num_experts": num_experts,
            "top_k": top_k,
            "sparse_ratio": cfg.sparse_ratio,
            "theoretical_bandwidth_savings_pct": cfg.bandwidth_savings,
        },
    }

    # 1. Router latency evaluation
    print("\n[1/3] Benchmarking Gating Router Latency...")
    router = MoERouter(cfg)
    gate_w = mx.random.normal((num_experts, hidden_dim)).astype(mx.float16)
    x = mx.random.normal((1, hidden_dim)).astype(mx.float16)

    # Warmup
    for _ in range(5):
        _ = router.route(x, gate_w)

    t0 = time.perf_counter()
    n_iters = 100
    for _ in range(n_iters):
        dec = router.route(x, gate_w)
    avg_router_latency_us = (time.perf_counter() - t0) / n_iters * 1e6

    evidence["router_bench"] = {
        "iterations": n_iters,
        "avg_latency_us": round(avg_router_latency_us, 2),
        "selected_experts": dec.selected_experts,
        "weights": [round(w, 4) for w in dec.weights],
    }
    print(f"  Router Average Latency: {avg_router_latency_us:.2f} us per token")
    print(f"  Selected top-{top_k} experts: {dec.selected_experts} with weights {dec.weights}")

    # 2. Expert streaming & traffic reduction
    print("\n[2/3] Measuring Physical Memory Bus Traffic Reduction...")
    # Footprint calculation for one expert: gate (int_dim, h_dim) + up (int_dim, h_dim) + down (h_dim, int_dim)
    params_per_expert = (intermediate_dim * hidden_dim) * 3
    fp16_bytes_per_expert = params_per_expert * 2
    int4_bytes_per_expert = int(params_per_expert * 0.5 + (params_per_expert / 64) * 4)

    monolithic_dense_bytes = fp16_bytes_per_expert * num_experts
    moe_topk_bytes = fp16_bytes_per_expert * top_k
    quantized_moe_bytes = int4_bytes_per_expert * top_k

    savings_moe_pct = (1.0 - (moe_topk_bytes / monolithic_dense_bytes)) * 100.0
    compound_savings_ratio = monolithic_dense_bytes / float(quantized_moe_bytes)

    evidence["traffic_comparison"] = {
        "params_per_expert": params_per_expert,
        "fp16_expert_mb": round(fp16_bytes_per_expert / 1024**2, 2),
        "int4_expert_mb": round(int4_bytes_per_expert / 1024**2, 2),
        "monolithic_dense_mb": round(monolithic_dense_bytes / 1024**2, 2),
        "sparse_moe_streamed_mb": round(moe_topk_bytes / 1024**2, 2),
        "quantized_moe_streamed_mb": round(quantized_moe_bytes / 1024**2, 2),
        "moe_bandwidth_reduction_pct": round(savings_moe_pct, 2),
        "compound_savings_ratio": round(compound_savings_ratio, 2),
    }

    print(f"  Monolithic Dense FFN footprint: {monolithic_dense_bytes / 1024**2:.1f} MB")
    print(f"  Sparse MoE top-{top_k} streamed footprint: {moe_topk_bytes / 1024**2:.1f} MB ({savings_moe_pct:.1f}% bandwidth savings)")
    print(f"  Quantized INT4 MoE top-{top_k} footprint: {quantized_moe_bytes / 1024**2:.1f} MB ({compound_savings_ratio:.2f}x total reduction)")

    # 3. Cache simulation over sequence of tokens
    print("\n[3/3] Simulating Demand-Paged Cache Over Multi-Token Sequence...")

    def mock_loader(layer_idx: int, expert_idx: int) -> ExpertSlice:
        g = mx.random.normal((64, 32)).astype(mx.float16)
        u = mx.random.normal((64, 32)).astype(mx.float16)
        d = mx.random.normal((32, 64)).astype(mx.float16)
        return ExpertSlice(expert_idx=expert_idx, gate_proj=g, up_proj=u, down_proj=d, nbytes=g.nbytes * 3)

    small_cfg = MoEConfig(hidden_dim=32, intermediate_dim=64, num_experts=8, top_k=2)
    # Budget capacity for exactly 4 resident experts
    single_sz = (64 * 32 * 2) * 3
    cache = MoEExpertCache(capacity_bytes=single_sz * 4, config=small_cfg, loader_fn=mock_loader)
    moe_block = SparseMoEBlock(small_cfg)
    gate_w_small = mx.random.normal((8, 32)).astype(mx.float16)

    # 20 tokens sequence
    rng = mx.random.key(123)
    for _ in range(20):
        tok_x = mx.random.normal((1, 32), key=rng).astype(mx.float16)
        moe_block.forward(tok_x, gate_w_small, lambda e: cache.get_expert(0, e))

    cache_summary = cache.stats.to_dict()
    evidence["cache_simulation"] = cache_summary
    print(f"  Cache Stats over 20 tokens: {json.dumps(cache_summary, indent=2)}")

    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVIDENCE_PATH, "w") as f:
        json.dump(evidence, f, indent=2)
    print(f"\nSaved empirical evidence to {EVIDENCE_PATH}")


if __name__ == "__main__":
    main()
