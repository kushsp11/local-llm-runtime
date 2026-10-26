"""M12 — Fused Multi-Page Dispatch & Vectorized Attention Tests.

Covers:
- Fused single-dispatch paged attention across multiple physical pages
- Grouped-Query Attention (9 Q heads to 3 KV heads, ratio 3)
- Vectorized float4 SIMD register acceleration
- Online softmax numerical continuity across 1, 2, 3, and many pages
- Sequence length sweep [15, 16, 17, 31, 32, 33, 64, 128, 256, 512, 1024]
- Strict BF16 1-ULP numerical bound (max diff <= 1.5625e-02 vs MLX)
- End-to-end SmolLM2-135M generation equivalence with attention_variant='fused'
"""
from __future__ import annotations

import mlx.core as mx
import pytest

from llmrt.device import is_apple_silicon_available
from llmrt.device.metal import MetalExecutionBackend
from llmrt.execution.causal_lm import CausalLM
from llmrt.execution.kv_manager import KVBlock
from llmrt.execution.page_table import KVPageTable, paged_attention

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and Metal",
)


@requires_apple_silicon
def test_fused_paged_attention_gqa_correctness():
    backend = MetalExecutionBackend(attention_variant="fused")
    pt = KVPageTable(layer_idx=0)

    # 3 blocks with 16, 16, and 1 tokens (total 33 tokens)
    b1 = KVBlock("b0", 0, 0, 0, 3, 64, 16)
    b1.k_device = mx.random.normal((3, 16, 64)).astype(mx.bfloat16)
    b1.v_device = mx.random.normal((3, 16, 64)).astype(mx.bfloat16)
    b1.token_count = 16

    b2 = KVBlock("b1", 0, 1, 16, 3, 64, 16)
    b2.k_device = mx.random.normal((3, 16, 64)).astype(mx.bfloat16)
    b2.v_device = mx.random.normal((3, 16, 64)).astype(mx.bfloat16)
    b2.token_count = 16

    b3 = KVBlock("b2", 0, 2, 32, 3, 64, 16)
    b3.k_device = mx.random.normal((3, 1, 64)).astype(mx.bfloat16)
    b3.v_device = mx.random.normal((3, 1, 64)).astype(mx.bfloat16)
    b3.token_count = 1

    pt.register_page(b1)
    pt.register_page(b2)
    pt.register_page(b3)

    q = mx.random.normal((1, 9, 1, 64)).astype(mx.bfloat16)

    out_mlx = paged_attention(q, pt, use_online_softmax=True)
    out_fused = paged_attention(q, pt, backend=backend, use_online_softmax=True)

    max_diff = mx.max(mx.abs(out_mlx - out_fused)).item()
    assert out_fused.shape == (1, 9, 1, 64)
    assert out_fused.dtype == mx.bfloat16
    assert max_diff <= 0.015625, f"Fused diff exceeded 1-ULP: {max_diff}"


@requires_apple_silicon
def test_fused_paged_attention_sequence_length_sweep():
    backend_fused = MetalExecutionBackend(attention_variant="fused")
    backend_base = MetalExecutionBackend(attention_variant="baseline")

    seq_lens = [15, 16, 17, 31, 32, 33, 64, 128, 256, 512, 1024]
    for sl in seq_lens:
        pt = KVPageTable(layer_idx=0)
        pos = 0
        blk_idx = 0
        rem = sl
        while rem > 0:
            take = min(rem, 16)
            b = KVBlock(f"b_{blk_idx}", 0, blk_idx, pos, 3, 64, 16, "bfloat16")
            b.k_device = mx.random.normal((3, take, 64)).astype(mx.bfloat16)
            b.v_device = mx.random.normal((3, take, 64)).astype(mx.bfloat16)
            b.token_count = take
            pt.register_page(b)
            pos += take
            rem -= take
            blk_idx += 1

        q = mx.random.normal((1, 9, 1, 64)).astype(mx.bfloat16)
        out_mlx = paged_attention(q, pt, use_online_softmax=True)
        out_fused = paged_attention(q, pt, backend=backend_fused, use_online_softmax=True)
        out_base = paged_attention(q, pt, backend=backend_base, use_online_softmax=True)

        err_mlx_fused = mx.max(mx.abs(out_mlx - out_fused)).item()
        err_base_fused = mx.max(mx.abs(out_base - out_fused)).item()

        assert err_mlx_fused <= 0.015625, f"Len {sl} exceeded 1-ULP bound: {err_mlx_fused}"
        assert err_base_fused <= 0.015625


@requires_apple_silicon
def test_fused_smollm2_generation_determinism():
    prompt = "The quick brown fox jumps over the lazy dog."
    lm_mlx = CausalLM.from_pretrained("models/SmolLM2-135M", device_capacity_bytes=512 * 1024 * 1024)
    toks_mlx = lm_mlx.generate(prompt, max_new_tokens=8, add_bos=False)

    lm_fused = CausalLM.from_pretrained("models/SmolLM2-135M", device_capacity_bytes=512 * 1024 * 1024)
    lm_fused._backend = MetalExecutionBackend(attention_variant="fused")

    runs = []
    for _ in range(3):
        lm_fused.reset()
        toks = lm_fused.generate(prompt, max_new_tokens=8, add_bos=False)
        runs.append(toks)

    assert runs[0] == toks_mlx, f"Fused tokens {runs[0]} did not match MLX tokens {toks_mlx}"
    assert runs[0] == runs[1] == runs[2], "Fused generation was not deterministic across repeats"
