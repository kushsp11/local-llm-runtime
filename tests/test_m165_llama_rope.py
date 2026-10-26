"""M16.5 — Tests for Llama 3.2 3B RoPE Configuration and Frequencies."""
from __future__ import annotations

import mlx.core as mx
import pytest
from llmrt.execution.segment import compute_llama_rope_freqs
from llmrt.execution.incremental import _rope_mlx


def test_llama3_rope_frequencies():
    """Verify compute_llama_rope_freqs against reference scaling."""
    head_dim = 128
    theta = 500000.0
    scaling = {
        "factor": 32.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "llama3",
    }
    freqs = compute_llama_rope_freqs(head_dim, theta, scaling)
    assert freqs is not None
    assert freqs.shape == (head_dim // 2,)

    # Apply RoPE via _rope_mlx with freqs
    x = mx.random.normal((24, 1, head_dim)).astype(mx.float16)
    out_with_freqs = _rope_mlx(x, offset=10, theta=theta, traditional=False, rope_freqs=freqs)
    assert out_with_freqs.shape == x.shape

    # Contrast against default standard RoPE without freqs
    out_default = _rope_mlx(x, offset=10, theta=theta, traditional=False, rope_freqs=None)
    diff = mx.max(mx.abs(out_with_freqs - out_default)).item()
    # At position 10, frequencies differ due to Llama 3 frequency scaling
    assert diff > 0.0, "Expected difference between scaled and unscaled RoPE"
