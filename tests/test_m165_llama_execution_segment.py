"""M16.5 — Tests for Llama 3.2 3B ExecutionSegment compiled execution."""
from __future__ import annotations

import mlx.core as mx
import pytest
from llmrt.execution.segment import ExecutionSegment


def test_llama_execution_segment_creation_and_compilation():
    """Verify ExecutionSegment initializes and compiles for Llama 3.2 3B geometry."""
    scaling = {
        "factor": 32.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "llama3",
    }
    seg = ExecutionSegment(
        layer_id=0,
        num_heads=24,
        num_kv_heads=8,
        head_dim=128,
        eps=1e-5,
        theta=500000.0,
        traditional_rope=False,
        rope_scaling=scaling,
    )
    assert seg.segment_id == "layer_segment_0"
    assert seg.rope_freqs is not None
    assert seg._compiled_fn is not None

    # Verify execution with synthetic tensors
    H = 24 * 128  # 3072
    QKV = (24 + 8 + 8) * 128  # 5120
    I = 8192

    x = mx.random.normal((1, H)).astype(mx.float16)
    weights = (
        mx.ones((H,)).astype(mx.float16),
        mx.random.normal((QKV, H)).astype(mx.float16),
        mx.random.normal((H, H)).astype(mx.float16),
        mx.ones((H,)).astype(mx.float16),
        mx.random.normal((I, H)).astype(mx.float16),
        mx.random.normal((I, H)).astype(mx.float16),
        mx.random.normal((H, I)).astype(mx.float16),
    )

    out, k_new, v_new = seg.execute(x, weights, k_history=None, v_history=None, offset=0)
    mx.eval(out, k_new, v_new)
    assert out.shape == (1, H)
    assert k_new.shape == (8, 1, 128)
    assert v_new.shape == (8, 1, 128)
