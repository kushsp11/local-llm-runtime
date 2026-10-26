"""M20 — Demand-Paged Expert Streaming Tests.

Validates that only the active top-k experts are fetched into device memory,
while unselected experts remain in storage with zero transfer overhead.
"""
from __future__ import annotations

import pytest

from llmrt.models.moe import MoEConfig, ExpertSlice, SparseMoEBlock
from llmrt.execution.moe_scheduler import MoEExpertCache


def test_demand_paged_expert_fetching() -> None:
    import mlx.core as mx

    cfg = MoEConfig(hidden_dim=32, intermediate_dim=64, num_experts=8, top_k=2)

    # Track which experts are physically accessed
    loaded_experts = set()

    def mock_loader(layer_idx: int, expert_idx: int) -> ExpertSlice:
        loaded_experts.add(expert_idx)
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

    cache = MoEExpertCache(capacity_bytes=1024 * 1024, config=cfg, loader_fn=mock_loader)
    moe_block = SparseMoEBlock(cfg)

    x = mx.ones((1, 32)).astype(mx.float16)
    # Direct routing towards experts 1 and 5
    gate_w = mx.zeros((8, 32)).astype(mx.float16)
    gate_w[1, 0] = 10.0
    gate_w[5, 0] = 5.0

    out, decision = moe_block.forward(x, gate_w, lambda e: cache.get_expert(0, e))

    assert decision.selected_experts == [1, 5]
    # EXACTLY experts 1 and 5 were loaded; 0, 2, 3, 4, 6, 7 were NEVER loaded
    assert loaded_experts == {1, 5}
    assert cache.stats.cache_misses == 2
    assert cache.stats.total_requests == 2

    # Second execution with same inputs -> must be 100% cache hits
    out2, decision2 = moe_block.forward(x, gate_w, lambda e: cache.get_expert(0, e))
    assert decision2.selected_experts == [1, 5]
    assert cache.stats.cache_hits == 2
    assert cache.stats.total_requests == 4
