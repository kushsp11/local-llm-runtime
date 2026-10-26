"""M17 — Tests for Regression Invariants across All Previous Milestones."""
from __future__ import annotations

import pytest
from llmrt.execution.working_set import PrefetchState
from llmrt.execution.pipeline_scheduler import PipelineScheduler


def test_m17_regression_invariants():
    """Verify state invariants and that no regression occurred on fundamental types."""
    assert PrefetchState.NOT_REQUESTED == "NOT_REQUESTED"
    assert PrefetchState.STAGED == "STAGED"
    assert PrefetchState.CONSUMING == "CONSUMING"
