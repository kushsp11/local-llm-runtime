"""M18 — Regression Invariant Tests."""
from __future__ import annotations

import pytest
from llmrt.execution.working_set import PrefetchState
from llmrt.execution.pipeline_scheduler import PipelineScheduler, HeadroomTelemetry


def test_m18_regression_invariants():
    """Verify that all state enums and data contracts are preserved."""
    assert PrefetchState.NOT_REQUESTED == "NOT_REQUESTED"
    assert PrefetchState.STAGED == "STAGED"
    assert PrefetchState.CONSUMING == "CONSUMING"
    assert PrefetchState.DEFERRED == "DEFERRED"

    telem = HeadroomTelemetry(
        total_capacity_bytes=1000,
        static_bytes=200,
        kv_budget_bytes=50,
        layer_working_set_bytes=300,
        streamable_headroom_bytes=750,
        headroom_ratio=2.5,
        can_double_buffer=True,
        effective_mode="PIPELINED_DOUBLE_BUFFER",
    )
    d = telem.to_dict()
    assert d["can_double_buffer"] is True
    assert d["headroom_ratio"] == 2.5
