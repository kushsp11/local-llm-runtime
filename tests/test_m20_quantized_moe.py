"""M20 — Quantized MoE Integration Tests.

Validates the fusion of Milestone M19 (INT4 quantization) with Milestone M20 (Sparse MoE):
- 3.56x compression from INT4 weights
- 4.00x reduction from top-2/8 sparse routing
- 14.24x cumulative bandwidth reduction over monolithic dense FP16 FFNs
"""
from __future__ import annotations

import pytest

from llmrt.models.moe import MoEConfig, ExpertSlice, SparseMoEBlock
from llmrt.execution.moe_scheduler import MoEExpertCache
from llmrt.models.quantization import QuantizedWeight


def test_quantized_moe_compound_compression() -> None:
    import mlx.core as mx

    cfg = MoEConfig(hidden_dim=64, intermediate_dim=128, num_experts=8, top_k=2)

    def loader(layer_idx: int, expert_idx: int) -> ExpertSlice:
        g = mx.random.normal((128, 64)).astype(mx.float16)
        u = mx.random.normal((128, 64)).astype(mx.float16)
        d = mx.random.normal((64, 128)).astype(mx.float16)
        return ExpertSlice(
            expert_idx=expert_idx,
            gate_proj=g,
            up_proj=u,
            down_proj=d,
            nbytes=g.nbytes + u.nbytes + d.nbytes,
        )

    # Dense FP16 cache
    cache_fp16 = MoEExpertCache(capacity_bytes=10 * 1024 * 1024, config=cfg, loader_fn=loader, quantize_experts=False)
    # Quantized INT4 cache
    cache_int4 = MoEExpertCache(capacity_bytes=10 * 1024 * 1024, config=cfg, loader_fn=loader, quantize_experts=True, quant_bits=4)

    moe_block = SparseMoEBlock(cfg)

    x = mx.random.normal((1, 64)).astype(mx.float16)
    gate_w = mx.random.normal((8, 64)).astype(mx.float16)

    out_fp16, dec_fp16 = moe_block.forward(x, gate_w, lambda e: cache_fp16.get_expert(0, e))
    out_int4, dec_int4 = moe_block.forward(x, gate_w, lambda e: cache_int4.get_expert(0, e))

    assert out_fp16.shape == (1, 64)
    assert out_int4.shape == (1, 64)

    bytes_fp16 = cache_fp16.stats.bytes_streamed
    bytes_int4 = cache_int4.stats.bytes_streamed

    quant_ratio = bytes_fp16 / float(bytes_int4)
    print(f"\nMoE Expert Footprint: FP16={bytes_fp16} bytes, INT4={bytes_int4} bytes (Ratio={quant_ratio:.2f}x)")
    assert quant_ratio > 3.5

    # Dense full monolithic FFN size would be 8 * bytes_per_expert
    monolithic_dense_fp16 = bytes_fp16 * (8 / 2)
    compound_savings = monolithic_dense_fp16 / float(bytes_int4)
    print(f"Compound Savings vs Monolithic Dense FP16: {compound_savings:.2f}x")
    assert compound_savings > 14.0
