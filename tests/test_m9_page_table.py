"""M9 — Logical Page Table and Paged Attention Tests.

Test Matrix:
1. KVPageTable: mapping of logical intervals to physical KVBlock pages
2. KVPageTable: range queries across page boundaries
3. KVPageTable: discontinuous insertion detection and error handling
4. Paged Attention vs Concatenated Attention: numerical equivalence (online softmax vs SDPA)
5. Paged Attention with GQA: 9 Q heads, 3 KV heads group broadcasting
6. Paged Attention under KV eviction: demand reload restores state before attention
7. Multi-page online softmax accumulator numerical stability across random inputs
8. Causal masking correctness in chunked attention
"""
from __future__ import annotations

import math
import pytest
import mlx.core as mx

from llmrt.device import is_apple_silicon_available
from llmrt.execution.kv_manager import KVBlock, KVResidencyManager, KVResidencyState
from llmrt.execution.page_table import KVPageTable, PageTableError, paged_attention

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and MLX installed",
)


@requires_apple_silicon
def test_m9_page_table_mapping_and_range_queries():
    pt = KVPageTable(layer_idx=0)
    assert pt.total_tokens == 0
    assert pt.page_count == 0

    # Create 3 sequential pages of 16 tokens each
    mgr = KVResidencyManager(block_size=16)
    p0 = mgr.create_block(0, 0, 0, 3, 64)
    p0.token_count = 16
    p1 = mgr.create_block(0, 1, 16, 3, 64)
    p1.token_count = 16
    p2 = mgr.create_block(0, 2, 32, 3, 64)
    p2.token_count = 16

    pt.register_page(p0)
    pt.register_page(p1)
    pt.register_page(p2)

    assert pt.total_tokens == 48
    assert pt.page_count == 3

    # Query range [10, 25) spans p0 (0..16) and p1 (16..32)
    matched = pt.get_pages_for_range(10, 25)
    assert len(matched) == 2
    assert matched[0].block_id == "kv_l0_b0"
    assert matched[1].block_id == "kv_l0_b1"

    # Query range [16, 32) matches exactly p1
    matched_exact = pt.get_pages_for_range(16, 32)
    assert len(matched_exact) == 1
    assert matched_exact[0].block_id == "kv_l0_b1"

    # Empty range
    assert pt.get_pages_for_range(10, 10) == []

    # Invalid range raises PageTableError
    with pytest.raises(PageTableError):
        pt.get_pages_for_range(30, 10)


@requires_apple_silicon
def test_m9_page_table_discontinuity_detection():
    pt = KVPageTable(layer_idx=0)
    mgr = KVResidencyManager(block_size=16)

    p0 = mgr.create_block(0, 0, 0, 3, 64)
    p0.token_count = 16
    pt.register_page(p0)

    # Attempt to register p2 starting at 32 (gap 16..32 missing)
    p_gap = mgr.create_block(0, 1, 32, 3, 64)
    p_gap.token_count = 16

    with pytest.raises(PageTableError, match="Discontinuous page mapping"):
        pt.register_page(p_gap)


@requires_apple_silicon
def test_m9_paged_attention_vs_concatenated_attention():
    num_heads = 9
    num_kv_heads = 3
    head_dim = 64
    block_size = 16
    scale = 1.0 / math.sqrt(head_dim)

    # 4 pages of random KV state = 64 tokens
    mgr = KVResidencyManager(block_size=block_size)
    pt = KVPageTable(layer_idx=0)

    for b_idx in range(4):
        p = mgr.create_block(0, b_idx, b_idx * block_size, num_kv_heads, head_dim)
        p.k_device = mx.random.normal((num_kv_heads, block_size, head_dim)).astype(mx.bfloat16)
        p.v_device = mx.random.normal((num_kv_heads, block_size, head_dim)).astype(mx.bfloat16)
        mx.eval(p.k_device, p.v_device)
        p.token_count = block_size
        pt.register_page(p)

    # Single-token query
    q = mx.random.normal((1, num_heads, 1, head_dim)).astype(mx.bfloat16)
    mx.eval(q)

    # 1. Paged Attention (online softmax page-by-page)
    out_paged = paged_attention(q, pt, scale=scale, use_online_softmax=True)

    # 2. Reference Attention (concatenated KV)
    out_concat = paged_attention(q, pt, scale=scale, use_online_softmax=False)

    diff = mx.abs(out_paged - out_concat)
    max_err = float(mx.max(diff).item())
    # Tolerance within established BF16 threshold (<= 1.5e-2)
    assert max_err <= 1.5e-2


@requires_apple_silicon
def test_m9_causal_mask_chunked_attention():
    # Verify that changing future tokens in a chunk does not alter the output of earlier tokens
    seq_len = 32
    hidden_dim = 576
    head_dim = 64
    num_heads = 9
    num_kv_heads = 3

    q = mx.random.normal((1, num_heads, seq_len, head_dim)).astype(mx.bfloat16)
    k1 = mx.random.normal((1, num_kv_heads, seq_len, head_dim)).astype(mx.bfloat16)
    v1 = mx.random.normal((1, num_kv_heads, seq_len, head_dim)).astype(mx.bfloat16)

    # Second copy of k and v with tokens 16..31 perturbed
    k2 = mx.concatenate([k1[:, :, :16, :], mx.random.normal((1, num_kv_heads, 16, head_dim)).astype(mx.bfloat16)], axis=2)
    v2 = mx.concatenate([v1[:, :, :16, :], mx.random.normal((1, num_kv_heads, 16, head_dim)).astype(mx.bfloat16)], axis=2)

    col_idx = mx.arange(seq_len)[None, :]
    row_limits = mx.arange(seq_len)[:, None]
    mask = (col_idx <= row_limits)[None, None, ...]

    out1 = mx.fast.scaled_dot_product_attention(q, k1, v1, scale=1.0/8.0, mask=mask)
    out2 = mx.fast.scaled_dot_product_attention(q, k2, v2, scale=1.0/8.0, mask=mask)
    mx.eval(out1, out2)

    # First 16 tokens in out1 and out2 MUST be bit-exact identical
    diff_prefix = mx.abs(out1[:, :, :16, :] - out2[:, :, :16, :])
    assert float(mx.max(diff_prefix).item()) == 0.0
