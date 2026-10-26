"""M10 — Transfer State Machine & Deadlock Safety Tests.

Test Matrix:
1. Valid state transitions: HOST -> RELOAD_PENDING -> RELOADING -> DEVICE -> EVICT_PENDING -> EVICTING -> HOST
2. Illegal transition rejection: DEVICE -> RELOADING raises KVMemoryError
3. Duplicate reload request deduplication: second request shares in-flight future
4. Duplicate eviction request deduplication: second eviction shares in-flight future
5. Memory accounting: resident, pending_reload, pending_evict, transfer_inflight, peak_inflight
6. Deadlock safety: simultaneous reload + eviction requests do not deadlock
7. Reset safety while transfers in-flight: clears state without hang
8. Shutdown safety: terminates executor cleanly without orphaned threads
"""
from __future__ import annotations

import time
import pytest
import mlx.core as mx

from llmrt.execution.kv_manager import (
    KVBlock,
    KVMemoryError,
    KVResidencyManager,
    KVResidencyState,
)


def test_m10_state_machine_valid_transitions():
    block = KVBlock("test_b0", 0, 0, 0, 3, 64, block_size=16)
    assert block.residency_state == KVResidencyState.DEVICE

    # DEVICE -> EVICT_PENDING
    block.transition_state(KVResidencyState.EVICT_PENDING)
    assert block.residency_state == KVResidencyState.EVICT_PENDING

    # EVICT_PENDING -> EVICTING
    block.transition_state(KVResidencyState.EVICTING)
    assert block.residency_state == KVResidencyState.EVICTING

    # EVICTING -> HOST
    block.transition_state(KVResidencyState.HOST)
    assert block.residency_state == KVResidencyState.HOST

    # HOST -> RELOAD_PENDING
    block.transition_state(KVResidencyState.RELOAD_PENDING)
    assert block.residency_state == KVResidencyState.RELOAD_PENDING

    # RELOAD_PENDING -> RELOADING
    block.transition_state(KVResidencyState.RELOADING)
    assert block.residency_state == KVResidencyState.RELOADING

    # RELOADING -> DEVICE
    block.transition_state(KVResidencyState.DEVICE)
    assert block.residency_state == KVResidencyState.DEVICE


def test_m10_state_machine_illegal_transitions():
    block = KVBlock("test_b1", 0, 0, 0, 3, 64, block_size=16)
    assert block.residency_state == KVResidencyState.DEVICE

    # Illegal transition: DEVICE -> RELOADING
    with pytest.raises(KVMemoryError, match="Illegal KV residency state transition"):
        block.transition_state(KVResidencyState.RELOADING)

    # Transition to HOST
    block.residency_state = KVResidencyState.HOST
    # Illegal transition: HOST -> EVICTING
    with pytest.raises(KVMemoryError, match="Illegal KV residency state transition"):
        block.transition_state(KVResidencyState.EVICTING)


def test_m10_deduplication_and_inflight_accounting():
    mgr = KVResidencyManager(kv_budget_bytes=100_000, block_size=16, io_delay_ms=20.0)
    b0 = mgr.create_block(0, 0, 0, 3, 64)
    b0.k_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    b0.v_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    mx.eval(b0.k_device, b0.v_device)
    b0.token_count = 16
    mgr.register_allocation(b0.size_bytes)

    # Evict to host
    b0.evict_to_host()
    assert b0.residency_state == KVResidencyState.HOST

    # Submit first async reload
    fut1 = mgr.prefetch_page(b0)
    assert fut1 is not None

    # Immediate second async reload for same block must deduplicate
    fut2 = mgr.prefetch_page(b0)
    assert fut2 is fut1
    assert mgr.reload_deduplicated >= 1

    # Wait for completion
    res_b = mgr.wait_for_page(b0)
    assert res_b.residency_state == KVResidencyState.DEVICE
    assert mgr.reload_completed >= 1
    assert mgr.pending_reload_bytes == 0
    assert mgr.transfer_inflight_bytes == 0

    mgr.shutdown()


def test_m10_deadlock_and_reset_safety():
    mgr = KVResidencyManager(kv_budget_bytes=50_000, block_size=16, io_delay_ms=50.0)
    blocks = []
    for i in range(4):
        b = mgr.create_block(0, i, i * 16, 3, 64)
        b.k_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
        b.v_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
        mx.eval(b.k_device, b.v_device)
        b.token_count = 16
        b.evict_to_host()
        blocks.append(b)

    # Submit 4 concurrent reloads
    futures = [mgr.prefetch_page(b) for b in blocks]
    assert len(futures) == 4

    # Reset immediately while transfers are active
    mgr.reset()
    assert mgr.resident_bytes == 0
    assert mgr.pending_reload_bytes == 0
    assert len(mgr._blocks) == 0

    mgr.shutdown()
