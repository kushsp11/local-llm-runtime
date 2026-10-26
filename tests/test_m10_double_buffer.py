"""M10 — Double Buffering Working Sets Tests.

Test Matrix:
1. Working set assignment: assign pages to Set A and Set B
2. Concurrent execution: compute(A) while reload(B)
3. Alternating pipeline: compute(B) while evict(A)
4. Working set barrier: wait_working_set ensures all member pages are ready
5. Double buffer throughput improvement under transfer latency
"""
from __future__ import annotations

import time
import pytest
import mlx.core as mx

from llmrt.execution.kv_manager import (
    KVBlock,
    KVResidencyManager,
    KVResidencyState,
)


def test_m10_double_buffer_alternation():
    mgr = KVResidencyManager(kv_budget_bytes=100_000, block_size=16, io_delay_ms=30.0)

    # Create 2 blocks for Set A and 2 blocks for Set B
    set_a_blocks = []
    for i in range(2):
        b = mgr.create_block(0, i, i * 16, 3, 64)
        b.k_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
        b.v_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
        mx.eval(b.k_device, b.v_device)
        b.token_count = 16
        set_a_blocks.append(b)

    set_b_blocks = []
    for i in range(2, 4):
        b = mgr.create_block(0, i, i * 16, 3, 64)
        b.k_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
        b.v_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
        mx.eval(b.k_device, b.v_device)
        b.token_count = 16
        b.evict_to_host()
        set_b_blocks.append(b)

    mgr.assign_working_set("A", [b.block_id for b in set_a_blocks])
    mgr.assign_working_set("B", [b.block_id for b in set_b_blocks])

    # 1. Pipeline: compute on A while prefetching B
    fut_b = mgr.prefetch_working_set("B")
    assert len(fut_b) == 2

    # Simulate computation on A
    t0_comp = time.perf_counter()
    time.sleep(0.025)
    t1_comp = time.perf_counter()
    mgr.record_compute_event(0, t0_comp, t1_comp)

    # 2. Wait for B
    ready_b = mgr.wait_working_set("B")
    assert all(b.residency_state == KVResidencyState.DEVICE for b in ready_b)

    # 3. Pipeline: compute on B while evicting A
    fut_evict_a = mgr.evict_working_set_async("A")
    assert len(fut_evict_a) == 2

    t0_comp_b = time.perf_counter()
    time.sleep(0.025)
    t1_comp_b = time.perf_counter()
    mgr.record_compute_event(1, t0_comp_b, t1_comp_b)

    # Wait for A eviction to finish
    for f in fut_evict_a:
        f.result()
    assert all(b.residency_state == KVResidencyState.HOST for b in set_a_blocks)

    mgr.shutdown()
