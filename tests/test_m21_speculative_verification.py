"""M21 — Speculative Verification & Rollback Tests.

Validates the verification mechanics:
- All candidates accepted -> bonus token emitted
- Rejection at index j -> target token accepted at j, subsequent tokens discarded
- Single fallback decode step when no draft candidates exist
"""
from __future__ import annotations

from unittest.mock import MagicMock
import pytest

from llmrt.execution.speculative import SpeculativeConfig, SpeculativeEngine, SpeculativeStepResult


class MockTargetModel:
    """Mock target model returning predefined token predictions."""

    def __init__(self, token_map: dict[int, int]) -> None:
        self.token_map = token_map

    def decode_step(self, token_id: int) -> tuple[int, Any]:
        return self.token_map.get(token_id, 999), None


def test_full_candidate_acceptance_with_bonus() -> None:
    # Target model transitions:
    # 10 -> 20, 20 -> 30, 30 -> 40, 40 -> 50
    model = MockTargetModel({10: 20, 20: 30, 30: 40, 40: 50})
    engine = SpeculativeEngine(target_model=model, config=SpeculativeConfig(draft_k=3))

    current_seq = [1, 2, 10]
    draft_candidates = [20, 30, 40]

    res = engine.verify_step(current_seq, draft_candidates)

    assert isinstance(res, SpeculativeStepResult)
    # All 3 draft candidates accepted
    assert res.accepted_tokens == [20, 30, 40]
    # Bonus token generated from 40 -> 50
    assert res.bonus_token == 50
    assert res.num_accepted == 3
    assert res.total_emitted == 4
    assert res.acceptance_rate == 1.0


def test_partial_acceptance_with_rejection() -> None:
    # Target model transitions:
    # 10 -> 20, 20 -> 99 (rejects candidate 30!)
    model = MockTargetModel({10: 20, 20: 99})
    engine = SpeculativeEngine(target_model=model, config=SpeculativeConfig(draft_k=3))

    current_seq = [1, 2, 10]
    draft_candidates = [20, 30, 40]

    res = engine.verify_step(current_seq, draft_candidates)

    # Candidate 20 accepted; candidate 30 rejected in favor of target's token 99
    assert res.accepted_tokens == [20, 99]
    assert res.bonus_token is None
    assert res.num_accepted == 2
    assert res.total_emitted == 2
    assert res.acceptance_rate == 2.0 / 3.0


def test_empty_draft_fallback() -> None:
    model = MockTargetModel({10: 20})
    engine = SpeculativeEngine(target_model=model, config=SpeculativeConfig(draft_k=3))

    current_seq = [1, 2, 10]
    res = engine.verify_step(current_seq, [])

    assert res.accepted_tokens == [20]
    assert res.bonus_token is None
    assert res.num_accepted == 1
    assert res.total_emitted == 1
    assert engine.telemetry["total_accepted_tokens"] == 1
    assert engine.telemetry["total_target_decode_steps"] == 1
    assert engine.tokens_per_target_decode_step == 1.0
    assert engine.tokens_per_target_forward == 1.0
