"""M16.5 — Tests for Llama 3.2 3B KV Cache Paging and Budgeting."""
from __future__ import annotations

import mlx.core as mx
import pytest
from llmrt.execution.kv_cache import KVCache
from llmrt.execution.kv_manager import KVResidencyManager


def test_llama_kv_cache_paging_and_append():
    """Verify KVCache appends and tracks pages with Llama 3.2 3B geometry."""
    H_kv = 8
    D = 128
    block_size = 16
    res_mgr = KVResidencyManager(kv_budget_bytes=64 * 1024, block_size=block_size)

    cache = KVCache(
        num_heads=24,
        head_dim=D,
        max_seq_len=512,
        num_kv_heads=H_kv,
        layer_idx=0,
        residency_manager=res_mgr,
        block_size=block_size,
    )

    # Append 32 tokens
    for i in range(32):
        k_tok = mx.random.normal((H_kv, 1, D)).astype(mx.float16)
        v_tok = mx.random.normal((H_kv, 1, D)).astype(mx.float16)
        cache.append(k_tok, v_tok)

    assert cache.seq_len == 32
    assert cache.page_table.page_count == 2
    assert cache.page_table.total_tokens == 32
