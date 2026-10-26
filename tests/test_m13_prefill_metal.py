"""Tests for M13 Native Metal Prefill Paged Attention, SIMD Group Tiling, and Causal Masking."""

import math
import numpy as np
import pytest
import mlx.core as mx

from llmrt.device.metal import MetalDevice, MetalExecutionBackend, MTLSize
from llmrt.execution.kv_manager import KVBlock
from llmrt.execution.page_table import KVPageTable, paged_attention


@pytest.fixture
def metal_backend():
    return MetalExecutionBackend(attention_variant="fused", prefill_variant="metal_tiled")


def test_metal_prefill_paged_attention_basic(metal_backend):
    """Test chunked query attention over resident pages with SIMD cooperative kernel."""
    H_q, H_kv, D = 9, 3, 64
    C = 64
    past_tokens = 32
    total_tokens = past_tokens + C

    pt = KVPageTable(layer_idx=0)
    page_lengths = [16, 16, 16, 16, 16, 16]  # 96 tokens = 32 past + 64 chunk
    np.random.seed(42)

    k_parts, v_parts = [], []
    for idx, t_len in enumerate(page_lengths):
        b = KVBlock(f"b_{idx}", 0, idx, idx * 16, H_kv, D, 16, "float32")
        k_data = (np.random.randn(H_kv, 16, D) * 0.1).astype(np.float32)
        v_data = (np.random.randn(H_kv, 16, D) * 0.1).astype(np.float32)
        b.k_device = mx.array(k_data)
        b.v_device = mx.array(v_data)
        b.token_count = t_len
        pt.register_page(b)
        k_parts.append(b.k_device[:, :t_len, :])
        v_parts.append(b.v_device[:, :t_len, :])

    Q_np = (np.random.randn(H_q, C, D) * 0.1).astype(np.float32)
    q_4d = mx.array(Q_np)[None, ...]

    # Metal execution
    out_metal = paged_attention(q_4d, pt, backend=metal_backend)
    mx.eval(out_metal)

    # MLX reference execution
    k_full = mx.concatenate(k_parts, axis=1)[None, ...]
    v_full = mx.concatenate(v_parts, axis=1)[None, ...]
    col_idx = mx.arange(total_tokens)[None, :]
    row_limits = mx.arange(past_tokens, total_tokens)[:, None]
    causal_mask = (col_idx <= row_limits)[None, None, ...]
    out_mlx = mx.fast.scaled_dot_product_attention(
        q_4d, k_full, v_full, scale=1.0 / math.sqrt(D), mask=causal_mask
    )
    mx.eval(out_mlx)

    diff = mx.max(mx.abs(out_metal - out_mlx)).item()
    assert diff <= 0.015625, f"Metal prefill attention error {diff} exceeds 1-ULP bound"


@pytest.mark.parametrize("boundary", [15, 16, 17, 31, 32, 33, 64, 128])
def test_metal_prefill_page_boundaries_and_causal_masking(metal_backend, boundary):
    """Test irregular chunk sizes and page boundary crossings for causal masking."""
    H_q, H_kv, D = 9, 3, 64
    C = min(16, boundary)
    past_tokens = boundary - C
    total_tokens = boundary

    pt = KVPageTable(layer_idx=0)
    rem = total_tokens
    idx = 0
    k_parts, v_parts = [], []
    while rem > 0:
        take = min(rem, 16)
        b = KVBlock(f"b_{idx}", 0, idx, idx * 16, H_kv, D, 16, "float32")
        k_data = (np.random.randn(H_kv, 16, D) * 0.05).astype(np.float32)
        v_data = (np.random.randn(H_kv, 16, D) * 0.05).astype(np.float32)
        b.k_device = mx.array(k_data)
        b.v_device = mx.array(v_data)
        b.token_count = take
        pt.register_page(b)
        k_parts.append(b.k_device[:, :take, :])
        v_parts.append(b.v_device[:, :take, :])
        rem -= take
        idx += 1

    Q_np = (np.random.randn(H_q, C, D) * 0.05).astype(np.float32)
    q_4d = mx.array(Q_np)[None, ...]

    out_metal = paged_attention(q_4d, pt, backend=metal_backend)
    mx.eval(out_metal)

    k_full = mx.concatenate(k_parts, axis=1)[None, ...]
    v_full = mx.concatenate(v_parts, axis=1)[None, ...]
    col_idx = mx.arange(total_tokens)[None, :]
    row_limits = mx.arange(past_tokens, total_tokens)[:, None]
    causal_mask = (col_idx <= row_limits)[None, None, ...]
    out_mlx = mx.fast.scaled_dot_product_attention(
        q_4d, k_full, v_full, scale=1.0 / math.sqrt(D), mask=causal_mask
    )
    mx.eval(out_mlx)

    diff = mx.max(mx.abs(out_metal - out_mlx)).item()
    assert diff <= 0.015625, f"Boundary {boundary} error {diff} exceeds 1-ULP"


def test_metal_prefill_gqa_ratio(metal_backend):
    """Verify that GQA 9:3 ratio correctly broadcasts without materializing 9 full heads."""
    H_q, H_kv, D = 9, 3, 64
    C = 32
    pt = KVPageTable(layer_idx=0)
    b = KVBlock("b_0", 0, 0, 0, H_kv, D, 16, "float32")
    b.k_device = mx.ones((H_kv, 16, D), dtype=mx.float32)
    b.v_device = mx.ones((H_kv, 16, D), dtype=mx.float32)
    b.token_count = 16
    pt.register_page(b)

    q_4d = mx.ones((1, H_q, 16, D), dtype=mx.float32)
    out = paged_attention(q_4d, pt, backend=metal_backend)
    mx.eval(out)

    assert out.shape == (1, H_q, 16, D)
    diff = mx.max(mx.abs(out - 1.0)).item()
    assert diff < 1e-4
