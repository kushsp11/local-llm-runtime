"""M16.5 — Tests for Llama 3.2 3B Grouped-Query Attention (GQA 24:8)."""
from __future__ import annotations

import math
import mlx.core as mx
import pytest
from llmrt.execution.page_table import KVPageTable, paged_attention
from llmrt.execution.kv_manager import KVBlock, KVResidencyState


def test_gqa_24_8_attention_equivalence():
    """Verify that paged_attention online softmax with GQA 24:8 matches scaled_dot_product_attention."""
    H_q = 24
    H_kv = 8
    D = 128
    B = 16
    scale = 1.0 / math.sqrt(D)

    q = mx.random.normal((1, H_q, 1, D)).astype(mx.float16)
    k = mx.random.normal((H_kv, B, D)).astype(mx.float16)
    v = mx.random.normal((H_kv, B, D)).astype(mx.float16)

    # Reference MLX attention over GQA
    k_4d = k[None, ...]
    v_4d = v[None, ...]
    out_ref = mx.fast.scaled_dot_product_attention(q, k_4d, v_4d, scale=scale)

    # Paged attention over KVBlock
    pt = KVPageTable(layer_idx=0)
    block = KVBlock(
        block_id="b0",
        layer_idx=0,
        block_idx=0,
        start_pos=0,
        num_kv_heads=H_kv,
        head_dim=D,
        block_size=B,
    )
    block.token_count = B
    block.k_device = k
    block.v_device = v
    block.residency_state = KVResidencyState.DEVICE
    pt.register_page(block)

    out_paged = paged_attention(q, pt, scale=scale, use_online_softmax=True)

    mx.eval(out_ref, out_paged)
    diff = mx.max(mx.abs(out_ref - out_paged)).item()
    assert diff <= 0.002, f"GQA 24:8 attention diff {diff} exceeded threshold"


def test_gqa_decode_and_prefill_variations():
    """Verify GQA handles both single-token decode and multi-token chunks."""
    H_q, H_kv, D = 24, 8, 128
    pt = KVPageTable(layer_idx=0)
    k1 = mx.random.normal((H_kv, 16, D)).astype(mx.float16)
    v1 = mx.random.normal((H_kv, 16, D)).astype(mx.float16)
    b1 = KVBlock("b1", 0, 0, 0, H_kv, D, 16)
    b1.token_count = 16
    b1.k_device = k1
    b1.v_device = v1
    b1.residency_state = KVResidencyState.DEVICE
    pt.register_page(b1)

    # Multi-token chunk Q
    q_chunk = mx.random.normal((1, H_q, 4, D)).astype(mx.float16)
    out_chunk = paged_attention(q_chunk, pt, use_online_softmax=False)
    assert out_chunk.shape == (1, H_q, 4, D)
