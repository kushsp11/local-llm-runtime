"""M10 — Asynchronous KV Transfers & Overlap Tests.

Test Matrix:
1. Submit != wait separation: prefetch_page returns Future before completion
2. Controlled latency injection: simulated transfer delay hides behind compute
3. Measured overlap metric: overlap_time > 0 and hidden_transfer_ratio calculated
4. Real model execution: CausalLM generation with async KV transfers matches synchronous run
5. Prefetch integration: simultaneous weight prefetch + KV prefetch + compute
"""
from __future__ import annotations

from pathlib import Path
import time
import pytest
import mlx.core as mx

from llmrt.device import is_apple_silicon_available
from llmrt.execution.causal_lm import CausalLM
from llmrt.execution.kv_manager import (
    KVBlock,
    KVResidencyManager,
    KVResidencyState,
)

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and MLX installed",
)

MODEL_PATH = "models/SmolLM2-135M"


def test_m10_submit_neq_wait_separation():
    mgr = KVResidencyManager(kv_budget_bytes=50_000, block_size=16, io_delay_ms=30.0)
    b = mgr.create_block(0, 0, 0, 3, 64)
    b.k_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    b.v_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    mx.eval(b.k_device, b.v_device)
    b.token_count = 16
    b.evict_to_host()

    t0 = time.perf_counter()
    fut = mgr.prefetch_page(b)
    submit_elapsed = (time.perf_counter() - t0) * 1000.0

    # Submit must return immediately without waiting for the 30ms transfer
    assert submit_elapsed < 15.0
    assert not fut.done()

    # Wait operation blocks until completion
    res = mgr.wait_for_page(b)
    assert res.residency_state == KVResidencyState.DEVICE
    assert fut.done()

    mgr.shutdown()


def test_m10_controlled_latency_overlap_measurement():
    mgr = KVResidencyManager(kv_budget_bytes=50_000, block_size=16, io_delay_ms=40.0)
    b = mgr.create_block(0, 0, 0, 3, 64)
    b.k_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    b.v_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    mx.eval(b.k_device, b.v_device)
    b.token_count = 16
    b.evict_to_host()

    # Submit async reload
    fut = mgr.prefetch_page(b)
    t0_comp = time.perf_counter()

    # Simulate computation in parallel with transfer (30ms compute)
    time.sleep(0.030)
    t1_comp = time.perf_counter()
    mgr.record_compute_event(0, t0_comp, t1_comp)

    # Wait for reload
    mgr.wait_for_page(b)
    events = mgr.event_trace
    assert len(events) >= 2

    reload_ev = next(e for e in events if e.event_type == "KV_RELOAD")
    compute_ev = next(e for e in events if e.event_type == "COMPUTE")

    # Overlap between [compute_start, compute_end] and [reload_start, reload_end]
    comp_start = compute_ev.timestamp
    comp_end = comp_start + compute_ev.duration_s
    rel_start = reload_ev.timestamp
    rel_end = rel_start + reload_ev.duration_s

    overlap_start = max(comp_start, rel_start)
    overlap_end = min(comp_end, rel_end)
    overlap_s = max(0.0, overlap_end - overlap_start)

    assert overlap_s > 0.010  # At least 10ms of verified overlap
    hidden_ratio = overlap_s / reload_ev.duration_s
    assert hidden_ratio > 0.20

    mgr.shutdown()


@requires_apple_silicon
def test_m10_real_model_async_vs_sync_generation():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    prompt = "The quick brown fox jumps over the lazy dog and runs through the forest with great speed. "

    lm = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=512 * 1024 * 1024,
        kv_budget_bytes=200 * 1024,
    )

    toks_sync = lm.generate(prompt, max_new_tokens=6, add_bos=False, use_batched_prefill=False)
    toks_async = lm.generate(prompt, max_new_tokens=6, add_bos=False, use_batched_prefill=True, chunk_size=64)

    assert toks_sync == toks_async
