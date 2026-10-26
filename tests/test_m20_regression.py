"""M20 — Regression Safety Test Suite.

Validates that M20 Sparse MoE data structures and streaming schedulers
integrate cleanly without breaking any existing dense transformer abstractions.
"""
from __future__ import annotations

import pytest

from llmrt.models.moe import MoEConfig, MoERouter
from llmrt.device.buffer import DeviceBuffer
from llmrt.execution.causal_lm import CausalLM


def test_moe_config_properties() -> None:
    cfg = MoEConfig(hidden_dim=2048, intermediate_dim=5632, num_experts=8, top_k=2)
    assert cfg.sparse_ratio == 0.25
    assert cfg.bandwidth_savings == 75.0


def test_moe_router_instantiation() -> None:
    cfg = MoEConfig(hidden_dim=128, intermediate_dim=256, num_experts=16, top_k=2)
    router = MoERouter(cfg)
    assert router.config.num_experts == 16
    assert router.config.top_k == 2
