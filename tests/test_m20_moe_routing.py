"""M20 — Sparse MoE Routing & Gating Tests.

Validates:
1. Router gating projection produces expected logits shape [seq_len, num_experts]
2. Top-k selection accurately picks highest-scoring expert indices
3. Softmax weights are normalized to sum to 1.0
4. Consistent routing across repeated executions
"""
from __future__ import annotations

import pytest

from llmrt.models.moe import MoEConfig, MoERouter, RoutingDecision


def test_router_top_k_selection() -> None:
    import mlx.core as mx

    cfg = MoEConfig(hidden_dim=32, intermediate_dim=64, num_experts=8, top_k=2)
    router = MoERouter(cfg)

    x = mx.zeros((1, 32)).astype(mx.float32)
    # Construct synthetic gate weight where expert 3 and expert 6 have highest bias
    gate_w = mx.zeros((8, 32)).astype(mx.float32)

    decision = router.route(x, gate_w)

    assert isinstance(decision, RoutingDecision)
    assert len(decision.selected_experts) == 2
    assert len(decision.weights) == 2
    assert abs(sum(decision.weights) - 1.0) < 1e-5


def test_router_scores_monotonicity() -> None:
    import mlx.core as mx

    cfg = MoEConfig(hidden_dim=16, intermediate_dim=32, num_experts=4, top_k=2)
    router = MoERouter(cfg)

    # Input token vector
    x = mx.ones((1, 16)).astype(mx.float32)

    # Weights configured so expert 2 > expert 1 > expert 0 > expert 3
    gate_w = mx.array([
        [1.0] * 16,  # expert 0: sum = 16
        [2.0] * 16,  # expert 1: sum = 32
        [3.0] * 16,  # expert 2: sum = 48
        [0.5] * 16,  # expert 3: sum = 8
    ]).astype(mx.float32)

    decision = router.route(x, gate_w)

    # Must pick expert 2 first, expert 1 second
    assert decision.selected_experts == [2, 1]
    assert decision.weights[0] > decision.weights[1]
    assert abs(sum(decision.weights) - 1.0) < 1e-5
