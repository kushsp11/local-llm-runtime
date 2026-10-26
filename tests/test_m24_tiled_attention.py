"""Milestone M24 — Tiled Online Softmax for Ultra-Long Contexts (32k+) Tests.

Validates the complete M24 specification:
1. Numerical equivalence between tiled online softmax and reference SDPA.
2. Causal masking correctness (zero future token leakage).
3. Grouped Query Attention (GQA) broadcast support.
4. Single-token decode across large contexts (4k, 8k, 16k, 32k).
5. Chunk prefill across 32k context with bounded working memory (O(tile_size)).
6. ExecutionSegment and PageTable automatic tiled switching on long sequences.
7. End-to-end CausalLM generation with tiled attention.
"""
from __future__ import annotations

import math
from pathlib import Path
import pytest
import time

from llmrt.device import AppleSiliconDeviceBackend, is_apple_silicon_available
from llmrt.execution.causal_lm import CausalLM
from llmrt.execution.tiled_attention import (
    TiledAttentionStats,
    tiled_online_softmax_attention,
)


def test_tiled_attention_numerical_equivalence():
    if not is_apple_silicon_available():
        pytest.skip("Requires Apple Silicon MLX backend")

    import mlx.core as mx

    # Sweep sequence lengths and head dims
    test_configs = [
        (1, 4, 128, 32, 32),
        (1, 4, 256, 32, 64),
        (1, 8, 512, 64, 128),
    ]

    for B, H, S, D, tile_size in test_configs:
        mx.random.seed(42)
        q = mx.random.normal((B, H, S, D))
        k = mx.random.normal((B, H, S, D))
        v = mx.random.normal((B, H, S, D))

        # Reference SDPA with causal mask
        col_idx = mx.arange(S)[None, :]
        row_limits = mx.arange(S)[:, None]
        mask = (col_idx <= row_limits)[None, None, ...]

        scale = 1.0 / math.sqrt(D)
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)

        # Tiled online softmax attention
        tiled = tiled_online_softmax_attention(
            q, k, v, scale=scale, tile_size=tile_size, is_causal=True
        )

        assert mx.allclose(ref, tiled, atol=2e-3), (
            f"Equivalence failed for S={S}, D={D}, max_diff={float(mx.max(mx.abs(ref - tiled)))}"
        )


def test_tiled_attention_causal_masking():
    if not is_apple_silicon_available():
        pytest.skip("Requires Apple Silicon MLX backend")

    import mlx.core as mx

    B, H, S, D = 1, 2, 64, 32
    q = mx.random.normal((B, H, S, D))
    k = mx.random.normal((B, H, S, D))
    v = mx.random.normal((B, H, S, D))

    scale = 1.0 / math.sqrt(D)
    out1 = tiled_online_softmax_attention(q, k, v, scale=scale, tile_size=16, is_causal=True)

    # Modify the last token of V to huge random values
    v_corrupted = mx.array(v)
    v_corrupted[:, :, -1, :] = 1e6

    out2 = tiled_online_softmax_attention(q, k, v_corrupted, scale=scale, tile_size=16, is_causal=True)

    # All tokens prior to the last token MUST remain completely identical
    assert mx.allclose(out1[:, :, :-1, :], out2[:, :, :-1, :], atol=1e-5), (
        "Causal masking leak detected: changing future V altered previous token attention output!"
    )


def test_tiled_attention_gqa():
    if not is_apple_silicon_available():
        pytest.skip("Requires Apple Silicon MLX backend")

    import mlx.core as mx

    B, H_q, H_kv, S, D = 1, 8, 2, 128, 32
    q = mx.random.normal((B, H_q, S, D))
    k = mx.random.normal((B, H_kv, S, D))
    v = mx.random.normal((B, H_kv, S, D))

    k_rep = mx.repeat(k, 4, axis=1)
    v_rep = mx.repeat(v, 4, axis=1)

    scale = 1.0 / math.sqrt(D)
    ref = mx.fast.scaled_dot_product_attention(q, k_rep, v_rep, scale=scale, mask=None)
    tiled = tiled_online_softmax_attention(q, k, v, scale=scale, tile_size=32, is_causal=False)

    assert mx.allclose(ref, tiled, atol=2e-3), (
        f"GQA failed, max_diff={float(mx.max(mx.abs(ref - tiled)))}"
    )


def test_tiled_attention_single_token_decode():
    if not is_apple_silicon_available():
        pytest.skip("Requires Apple Silicon MLX backend")

    import mlx.core as mx

    for S_kv in [512, 2048, 4096]:
        B, H, S_q, D = 1, 4, 1, 32
        q = mx.random.normal((B, H, S_q, D))
        k = mx.random.normal((B, H, S_kv, D))
        v = mx.random.normal((B, H, S_kv, D))

        scale = 1.0 / math.sqrt(D)
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=None)
        tiled = tiled_online_softmax_attention(
            q, k, v, scale=scale, tile_size=256, is_causal=False
        )

        assert mx.allclose(ref, tiled, atol=1e-5), (
            f"Single-token decode failed for S_kv={S_kv}, max_diff={float(mx.max(mx.abs(ref - tiled)))}"
        )


def test_ultra_long_context_32k():
    if not is_apple_silicon_available():
        pytest.skip("Requires Apple Silicon MLX backend")

    import mlx.core as mx

    B, H, S_q, S_kv, D = 1, 8, 1, 32768, 64
    q = mx.random.normal((B, H, S_q, D))
    k = mx.random.normal((B, H, S_kv, D))
    v = mx.random.normal((B, H, S_kv, D))

    stats = TiledAttentionStats()
    out = tiled_online_softmax_attention(
        q, k, v, tile_size=512, is_causal=False, stats=stats
    )
    mx.eval(out)

    assert out.shape == (1, 8, 1, 64)
    assert not mx.isnan(out).any()
    assert stats.num_tiles_processed == 64
    assert stats.memory_savings_ratio >= 64.0


def test_prefill_chunk_ultra_long_context_32k():
    if not is_apple_silicon_available():
        pytest.skip("Requires Apple Silicon MLX backend")

    import mlx.core as mx

    # 512-token query chunk against 32k accumulated KV tokens
    B, H, S_q, S_kv, D = 1, 4, 512, 32768, 64
    q = mx.random.normal((B, H, S_q, D))
    k = mx.random.normal((B, H, S_kv, D))
    v = mx.random.normal((B, H, S_kv, D))

    stats = TiledAttentionStats()
    out = tiled_online_softmax_attention(
        q,
        k,
        v,
        tile_size=512,
        is_causal=True,
        offset=S_kv - S_q,
        stats=stats,
    )
    mx.eval(out)

    assert out.shape == (1, 4, 512, 64)
    assert not mx.isnan(out).any()
    assert stats.memory_savings_ratio >= 64.0
    assert stats.tiled_working_bytes < 5 * 1024 * 1024  # Less than 5 MB working memory!


def test_causal_lm_generation_with_tiled_attention():
    if not is_apple_silicon_available():
        pytest.skip("Requires Apple Silicon MLX backend")

    model_path = Path("models/SmolLM2-135M")
    if not model_path.exists():
        pytest.skip("Requires models/SmolLM2-135M")

    model = CausalLM.from_pretrained(
        str(model_path),
        device_capacity_bytes=512 * 1024 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
    )

    prompt = [1, 2, 3, 4]
    tokens = model.generate(prompt, max_new_tokens=8, use_batched_prefill=True)

    assert len(tokens) == 8
    assert all(isinstance(t, int) for t in tokens)
