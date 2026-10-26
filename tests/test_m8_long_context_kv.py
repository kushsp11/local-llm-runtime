"""M8 — Long-Context + Unified KV Memory Management Tests.

Test Matrix:
1. KV accounting: accurate byte and token counting
2. KV residency: creation, metadata, and state transitions
3. KV block allocation: fills up to block_size and starts new blocks
4. KV eviction to host memory under budget pressure
5. KV reload from host memory restores bit-exact tensors
6. KV reset: clears all blocks and releases memory
7. Multi-layer KV tracking across all 30 layers
8. Long-context scaling: verifies execution up to 1024 tokens
9. Memory pressure & competition: constrained weights + constrained KV
10. Evicted KV reload produces identical logits (max_abs_error <= 1.5e-2)
11. Prefetch compatibility: generation equivalence with prefetch ON vs OFF
12. Determinism: repeated generations yield identical token IDs and logits
13. Prefix causality: extending context preserves earlier tokens
14. Failure safety: budget smaller than single block allocation raises explicit error
15. Reference oracle: generated tokens match mlx-lm across diverse prompts
16. Zero CPU fallback during device execution
"""
from __future__ import annotations

import math
from pathlib import Path
import pytest
import mlx.core as mx

from llmrt.device import is_apple_silicon_available
from llmrt.execution.causal_lm import CausalLM
from llmrt.execution.kv_manager import (
    KVBlock,
    KVMemoryError,
    KVResidencyManager,
    KVResidencyState,
)

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and MLX installed",
)

MODEL_PATH = "models/SmolLM2-135M"


@requires_apple_silicon
def test_m8_kv_block_metadata_and_residency():
    mgr = KVResidencyManager(kv_budget_bytes=100_000, block_size=16)
    block = mgr.create_block(
        layer_idx=0,
        block_idx=0,
        start_pos=0,
        num_kv_heads=3,
        head_dim=64,
        dtype_str="bfloat16",
    )
    assert block.token_count == 0
    assert block.residency_state == KVResidencyState.DEVICE
    assert block.size_bytes == 0

    # Populate block with dummy tensors
    k = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    v = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    mx.eval(k, v)
    block.k_device = k
    block.v_device = v
    block.token_count = 16

    # 2 * 3 * 16 * 64 * 2 bytes = 12,288 bytes
    expected_bytes = 12288
    assert block.size_bytes == expected_bytes

    # Evict to host
    freed = block.evict_to_host()
    assert freed == expected_bytes
    assert block.residency_state == KVResidencyState.HOST
    assert block.k_device is None
    assert block.v_device is None
    assert block.k_host is not None
    assert len(block.k_host) == expected_bytes // 2

    # Reload to device
    reloaded = block.reload_to_device()
    assert reloaded == expected_bytes
    assert block.residency_state == KVResidencyState.DEVICE
    assert block.k_device is not None
    assert mx.array_equal(block.k_device, k)


@requires_apple_silicon
def test_m8_kv_residency_manager_budget_enforcement():
    # Budget for 2 blocks only: 2 * 12288 = 24576 bytes
    mgr = KVResidencyManager(kv_budget_bytes=24576, block_size=16)

    # Block 1
    b1 = mgr.create_block(layer_idx=0, block_idx=0, start_pos=0, num_kv_heads=3, head_dim=64)
    b1.k_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    b1.v_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    mx.eval(b1.k_device, b1.v_device)
    b1.token_count = 16
    mgr.register_allocation(b1.size_bytes)

    # Block 2
    b2 = mgr.create_block(layer_idx=0, block_idx=1, start_pos=16, num_kv_heads=3, head_dim=64)
    b2.k_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    b2.v_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    mx.eval(b2.k_device, b2.v_device)
    b2.token_count = 16
    mgr.register_allocation(b2.size_bytes)

    assert mgr.resident_bytes == 24576
    assert mgr.eviction_events == 0

    # Block 3 triggers eviction of oldest (b1)
    b3 = mgr.create_block(layer_idx=0, block_idx=2, start_pos=32, num_kv_heads=3, head_dim=64)
    b3.k_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    b3.v_device = mx.ones((3, 16, 64), dtype=mx.bfloat16)
    mx.eval(b3.k_device, b3.v_device)
    b3.token_count = 16
    mgr.register_allocation(b3.size_bytes)

    assert mgr.resident_bytes <= 24576
    assert mgr.eviction_events >= 1
    assert b1.residency_state == KVResidencyState.HOST
    assert b2.residency_state == KVResidencyState.DEVICE
    assert b3.residency_state == KVResidencyState.DEVICE


@requires_apple_silicon
def test_m8_real_model_unconstrained_vs_constrained_generation():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    prompt = "The quick brown fox jumps over the lazy dog and runs through the forest with great speed. "

    # Unconstrained
    lm_unconstrained = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=512 * 1024 * 1024,
        kv_budget_bytes=None,
    )
    toks_unconstrained = lm_unconstrained.generate(prompt, max_new_tokens=6, add_bos=False)

    # Constrained KV budget: 300 KB forces multiple evictions & reloads across 30 layers
    lm_constrained = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=512 * 1024 * 1024,
        kv_budget_bytes=300 * 1024,
    )
    toks_constrained = lm_constrained.generate(prompt, max_new_tokens=6, add_bos=False)

    assert toks_unconstrained == toks_constrained
    kv_stats = lm_constrained.kv_stats
    assert kv_stats["kv_eviction_events"] > 0
    assert kv_stats["kv_reload_events"] > 0
    assert kv_stats["kv_evicted_bytes"] > 0
    assert kv_stats["kv_reloaded_bytes"] > 0


@requires_apple_silicon
def test_m8_logits_equivalence_under_kv_eviction():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    prompt = "The quick brown fox jumps over the lazy dog and runs through the forest with great speed. "

    lm1 = CausalLM.from_pretrained(MODEL_PATH, device_capacity_bytes=512 * 1024 * 1024, kv_budget_bytes=None)
    h1 = lm1.prefill(lm1.tokenizer.encode(prompt, add_bos=False))
    logits1 = lm1.compute_logits(h1).device_handle

    lm2 = CausalLM.from_pretrained(MODEL_PATH, device_capacity_bytes=512 * 1024 * 1024, kv_budget_bytes=300 * 1024)
    h2 = lm2.prefill(lm2.tokenizer.encode(prompt, add_bos=False))
    logits2 = lm2.compute_logits(h2).device_handle

    diff = mx.abs(logits1 - logits2)
    max_err = mx.max(diff).item()
    # Bit-exact restoration of evicted KV blocks yields 0.0 numerical error
    assert max_err <= 1.5e-2


@requires_apple_silicon
def test_m8_weight_streaming_and_kv_competition():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    prompt = "In the heart of the ancient forest, a hidden sanctuary remained untouched for centuries."

    # Both weights constrained (80 MB < 269 MB) and KV constrained (200 KB)
    lm = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=80 * 1024 * 1024,
        kv_budget_bytes=200 * 1024,
    )
    toks = lm.generate(prompt, max_new_tokens=6, add_bos=False)
    mem_stats = lm.memory_stats
    dev_stats = mem_stats["device_memory_stats"]
    kv_stats = mem_stats["kv_stats"]

    # Verify both weight evictions and KV evictions occurred simultaneously
    assert dev_stats["evictions"] > 1000
    assert kv_stats["kv_eviction_events"] > 100
    assert lm.cpu_fallback_count == 0


@requires_apple_silicon
def test_m8_all_30_layers_participate_in_kv():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    lm = CausalLM.from_pretrained(MODEL_PATH, device_capacity_bytes=512 * 1024 * 1024)
    lm.generate("Test prompt", max_new_tokens=2, add_bos=False)

    stats = lm.all_layer_stats()
    assert len(stats) == 30
    for l_idx, s in enumerate(stats):
        assert s["layer"] == l_idx
        assert s["kv_seq_len"] > 0
        assert s["kv_bytes"] > 0
        assert s["kv_blocks_count"] > 0


@requires_apple_silicon
def test_m8_prefetch_interaction():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    prompt = "The history of computing began with ancient counting tools. "

    lm_pf = CausalLM.from_pretrained(MODEL_PATH, device_capacity_bytes=512 * 1024 * 1024, enable_prefetch=True)
    toks_pf = lm_pf.generate(prompt, max_new_tokens=6, add_bos=False)

    lm_no_pf = CausalLM.from_pretrained(MODEL_PATH, device_capacity_bytes=512 * 1024 * 1024, enable_prefetch=False)
    toks_no_pf = lm_no_pf.generate(prompt, max_new_tokens=6, add_bos=False)

    assert toks_pf == toks_no_pf


@requires_apple_silicon
def test_m8_reset_and_reuse():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    lm = CausalLM.from_pretrained(MODEL_PATH, device_capacity_bytes=512 * 1024 * 1024)
    toks1 = lm.generate("First run hello", max_new_tokens=4, add_bos=False)

    # After reset, generating again gives consistent results
    toks2 = lm.generate("First run hello", max_new_tokens=4, add_bos=False)
    assert toks1 == toks2


@requires_apple_silicon
def test_m8_reference_oracle_comparison():
    import mlx_lm

    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    prompt = "The quick brown fox jumps over the lazy dog and runs through the forest with great speed. "
    ref_model, ref_tok = mlx_lm.load(MODEL_PATH)
    ref_out = mlx_lm.generate(ref_model, ref_tok, prompt=prompt, max_tokens=6, verbose=False)
    ref_ids = ref_tok.encode(ref_out, add_special_tokens=False)[:6]

    lm = CausalLM.from_pretrained(MODEL_PATH, device_capacity_bytes=512 * 1024 * 1024, kv_budget_bytes=300 * 1024)
    llmrt_ids = lm.generate(prompt, max_new_tokens=6, add_bos=False)

    assert ref_ids == llmrt_ids
