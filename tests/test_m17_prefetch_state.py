"""M17 — Tests for Prefetch State Machine Transitions."""
from __future__ import annotations

import pytest
from llmrt.execution.working_set import LayerWorkingSet, PrefetchState


def test_prefetch_state_transitions_and_timestamps():
    """Verify all 8 states transition correctly and record timestamps."""
    ws = LayerWorkingSet(layer_id=1)
    assert ws.prefetch_state == PrefetchState.NOT_REQUESTED

    # 1. REQUESTED
    ws.transition_to(PrefetchState.REQUESTED)
    assert ws.prefetch_state == PrefetchState.REQUESTED
    assert ws.timestamps.request_time is not None

    # 2. LOADING
    ws.transition_to(PrefetchState.LOADING)
    assert ws.prefetch_state == PrefetchState.LOADING
    assert ws.timestamps.load_start is not None

    # 3. STAGED
    ws.transition_to(PrefetchState.STAGED)
    assert ws.prefetch_state == PrefetchState.STAGED
    assert ws.timestamps.load_complete is not None
    assert ws.timestamps.staged_time is not None
    assert ws.is_ready

    # 4. CONSUMING
    ws.transition_to(PrefetchState.CONSUMING)
    assert ws.prefetch_state == PrefetchState.CONSUMING
    assert ws.timestamps.compute_start is not None

    # 5. RELEASE_PENDING
    ws.transition_to(PrefetchState.RELEASE_PENDING)
    assert ws.prefetch_state == PrefetchState.RELEASE_PENDING
    assert ws.timestamps.compute_end is not None
    assert ws.timestamps.release_time is not None

    # 6. EVICTED
    ws.transition_to(PrefetchState.EVICTED)
    assert ws.prefetch_state == PrefetchState.EVICTED
    assert ws.timestamps.eviction_time is not None
    assert not ws.is_ready
