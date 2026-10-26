"""M11 — Native Metal Paged Attention, GQA, and Numerical Correctness Tests.

Covers:
- Paged attention calculation with Metal shader vs MLX reference
- Grouped-Query Attention (9 Q heads to 3 KV heads, ratio 3)
- Online softmax accumulation stability across page boundaries
- Sequence length sweep [15, 16, 17, 31, 32, 33, 64, 128, 256, 512, 1024]
- Proof of BF16 1-ULP numerical bound (max diff <= 1.5625e-02)
- End-to-end SmolLM2-135M token generation equivalence between MLX and Metal
- 3-run generation determinism verification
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
def test_metal_paged_attention_gqa_correctness():
    metal_backend = MetalExecutionBackend()
    pt = KVPageTable(layer_idx=0)

    # 3 pages with 16, 16, and 1 tokens (total 33 tokens)
    b1 = KVBlock("b0", 0, 0, 0, 3, 64)
    b1.k_device = mx.random.normal((3, 16, 64)).astype(mx.bfloat16)
    b1.v_device = mx.random.normal((3, 16, 64)).astype(mx.bfloat16)
    b1.token_count = 16

    b2 = KVBlock("b1", 0, 1, 16, 3, 64)
    b2.k_device = mx.random.normal((3, 16, 64)).astype(mx.bfloat16)
    b2.v_device = mx.random.normal((3, 16, 64)).astype(mx.bfloat16)
    b2.token_count = 16

    b3 = KVBlock("b2", 0, 2, 32, 3, 64)
    b3.k_device = mx.random.normal((3, 1, 64)).astype(mx.bfloat16)
    b3.v_device = mx.random.normal((3, 1, 64)).astype(mx.bfloat16)
    b3.token_count = 1

    pt.register_page(b1)
    pt.register_page(b2)
    pt.register_page(b3)

    q = mx.random.normal((1, 9, 1, 64)).astype(mx.bfloat16)

    # Compare MLX vs Metal
    out_mlx = paged_attention(q, pt, use_online_softmax=True)
    out_metal = paged_attention(q, pt, backend=metal_backend, use_online_softmax=True)

    max_diff = mx.max(mx.abs(out_mlx - out_metal)).item()
    mean_diff = mx.mean(mx.abs(out_mlx - out_metal)).item()

    assert out_metal.shape == (1, 9, 1, 64)
    assert out_metal.dtype == mx.bfloat16
    # Maximum difference must be within BF16 single-ULP limit
    assert max_diff <= 0.015625, f"Diff exceeded 1-ULP: {max_diff}"
    assert mean_diff < 0.002


@requires_apple_silicon
def test_metal_paged_attention_sequence_length_sweep():
    metal_backend = MetalExecutionBackend()
    sweep_lens = [15, 16, 17, 31, 32, 33, 64, 128, 256, 512, 1024]

    for sl in sweep_lens:
        pt = KVPageTable(layer_idx=0)
        pos = 0
        blk_idx = 0
        rem = sl
        while rem > 0:
            take = min(rem, 16)
            b = KVBlock(f"b_{blk_idx}", 0, blk_idx, pos, 3, 64)
            b.k_device = mx.random.normal((3, take, 64)).astype(mx.bfloat16)
            b.v_device = mx.random.normal((3, take, 64)).astype(mx.bfloat16)
            b.token_count = take
            pt.register_page(b)
            pos += take
            rem -= take
            blk_idx += 1

        q = mx.random.normal((1, 9, 1, 64)).astype(mx.bfloat16)
        out_mlx = paged_attention(q, pt, use_online_softmax=True)
        out_metal = paged_attention(q, pt, backend=metal_backend, use_online_softmax=True)

        max_err = mx.max(mx.abs(out_mlx - out_metal)).item()
        mean_err = mx.mean(mx.abs(out_mlx - out_metal)).item()

        assert max_err <= 0.015625, f"Length {sl} failed 1-ULP check: {max_err}"
        assert mean_err < 0.002


@requires_apple_silicon
def test_metal_smollm2_token_agreement_and_determinism():
    prompt = "The quick brown fox jumps over the lazy dog."
    
    # MLX baseline
    lm_mlx = CausalLM.from_pretrained("models/SmolLM2-135M", device_capacity_bytes=512 * 1024 * 1024)
    toks_mlx = lm_mlx.generate(prompt, max_new_tokens=8, add_bos=False)

    # Metal backend
    metal_backend = MetalExecutionBackend()
    lm_metal = CausalLM.from_pretrained("models/SmolLM2-135M", device_capacity_bytes=512 * 1024 * 1024)
    lm_metal._backend = metal_backend

    # 3 repeats for determinism
    runs = []
    for _ in range(3):
        lm_metal.reset()
        toks = lm_metal.generate(prompt, max_new_tokens=8, add_bos=False)
        runs.append(toks)

    # Verify 100% token agreement
    assert runs[0] == toks_mlx, f"Metal tokens {runs[0]} did not match MLX tokens {toks_mlx}"
    assert runs[0] == runs[1] == runs[2], "Metal generation was not deterministic across repeats"
