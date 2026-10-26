"""M20 — MoE Memory & Bandwidth Reduction Tests.

Validates that evaluating top-2 experts out of 8 reduces physical memory
transfer bandwidth by >= 75% compared to monolithic dense FFNs, and verifies
cache capacity bounds enforcement.
"""
from __future__ import annotations

import pytest

from llmrt.models.moe import MoEConfig, ExpertSlice, SparseMoEBlock
from llmrt.execution.moe_scheduler import MoEExpertCache


def test_bandwidth_reduction_telemetry() -> None:
    import mlx.core as mx

    cfg = MoEConfig(hidden_dim=32, intermediate_dim=64, num_experts=8, top_k=2)

    def loader(layer_idx: int, expert_idx: int) -> ExpertSlice:
        g = mx.random.normal((64, 32)).astype(mx.float16)
        u = mx.random.normal((64, 32)).astype(mx.float16)
        d = mx.random.normal((32, 64)).astype(mx.float16)
        return ExpertSlice(
            expert_idx=expert_idx,
            gate_proj=g,
            up_proj=u,
            down_proj=d,
            nbytes=g.nbytes + u.nbytes + d.nbytes,
        )

    cache = MoEExpertCache(capacity_bytes=1024 * 1024, config=cfg, loader_fn=loader)
    moe_block = SparseMoEBlock(cfg)

    # Route 5 tokens
    gate_w = mx.random.normal((8, 32)).astype(mx.float16)
    for _ in range(5):
        x = mx.random.normal((1, 32)).astype(mx.float16)
        moe_block.forward(x, gate_w, lambda e: cache.get_expert(0, e))

    stats = cache.stats
    assert stats.total_requests == 10  # 5 tokens * top-2
    assert stats.bus_reduction_pct == 75.0
    assert stats.bandwidth_saved_bytes > 0


def test_expert_cache_capacity_eviction() -> None:
    import mlx.core as mx

    cfg = MoEConfig(hidden_dim=32, intermediate_dim=64, num_experts=8, top_k=2)

    single_expert_bytes = (64 * 32 * 2) * 2 + (32 * 64 * 2)  # ~12,288 bytes

    def loader(layer_idx: int, expert_idx: int) -> ExpertSlice:
        g = mx.zeros((64, 32)).astype(mx.float16)
        u = mx.zeros((64, 32)).astype(mx.float16)
        d = mx.zeros((32, 64)).astype(mx.float16)
        return ExpertSlice(
            expert_idx=expert_idx,
            gate_proj=g,
            up_proj=u,
            down_proj=d,
            nbytes=single_expert_bytes,
        )

    # Cache capacity can hold at most 3 experts
    cap = int(single_expert_bytes * 3.5)
    cache = MoEExpertCache(capacity_bytes=cap, config=cfg, loader_fn=loader)

    # Request expert 0, 1, 2 -> all fit
    e0 = cache.get_expert(0, 0)
    e1 = cache.get_expert(0, 1)
    e2 = cache.get_expert(0, 2)
    assert len(cache._resident) == 3
    assert cache.stats.evictions == 0

    # Request expert 3 -> must evict oldest (expert 0)
    e3 = cache.get_expert(0, 3)
    assert len(cache._resident) == 3
    assert (0, 0) not in cache._resident
    assert (0, 3) in cache._resident
    assert cache.stats.evictions == 1
