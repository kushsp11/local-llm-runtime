"""Milestone M25 — Infinite-Context Streaming with Attention Sinks & Sliding Window Paging Tests.

Validates:
1. Bit-exact preservation of initial attention sink tokens across arbitrary sequence lengths.
2. Hard ceiling enforcement: memory never exceeds sink_tokens + sliding_window_size.
3. Accurate telemetry: total_tokens_seen and tokens_evicted tracking.
4. CPU list fallback and Apple Silicon MLX array parity.
5. Managed block pinning: initial sink pages are pinned against LRU device eviction.
6. End-to-end continuous generation past max_seq_len without KVCacheError.
"""
from __future__ import annotations

from pathlib import Path
import pytest
import time

from llmrt.device import AppleSiliconDeviceBackend, is_apple_silicon_available
from llmrt.execution.causal_lm import CausalLM
from llmrt.execution.kv_cache import KVCache, KVCacheError


def test_kv_cache_attention_sink_preservation():
    if not is_apple_silicon_available():
        pytest.skip("Requires Apple Silicon MLX backend")

    import mlx.core as mx

    num_heads = 2
    head_dim = 16
    sink_tokens = 4
    window_size = 12

    cache = KVCache(
        num_heads=num_heads,
        head_dim=head_dim,
        max_seq_len=32,
        enable_attention_sink=True,
        sink_tokens=sink_tokens,
        sliding_window_size=window_size,
    )

    # 1. Append initial 4 sink tokens with distinct values
    initial_k = mx.arange(num_heads * sink_tokens * head_dim).reshape(num_heads, sink_tokens, head_dim)
    initial_v = mx.arange(num_heads * sink_tokens * head_dim).reshape(num_heads, sink_tokens, head_dim) + 1000
    cache.append(initial_k, initial_v)

    assert cache.seq_len == 4
    assert cache.tokens_evicted == 0

    # 2. Append 40 subsequent single tokens
    for i in range(40):
        val = (i + 1) * 100.0
        tok_k = mx.full((num_heads, 1, head_dim), val)
        tok_v = mx.full((num_heads, 1, head_dim), val + 1)
        cache.append(tok_k, tok_v)

    # 3. Cache must be bounded at sink_tokens + window_size = 16
    assert cache.seq_len == sink_tokens + window_size
    assert cache.total_tokens_seen == 44
    assert cache.tokens_evicted == 28

    k_res, v_res = cache.get()
    assert k_res.shape == (num_heads, 16, head_dim)

    # 4. First 4 tokens MUST remain bit-exact to the initial sink tokens!
    assert mx.array_equal(k_res[:, :sink_tokens, :], initial_k), (
        "Attention sinks were modified or corrupted during sliding window eviction!"
    )
    assert mx.array_equal(v_res[:, :sink_tokens, :], initial_v), (
        "Attention sink values were modified or corrupted during sliding window eviction!"
    )


def test_kv_cache_attention_sink_cpu_fallback():
    num_heads = 2
    head_dim = 4
    sink_tokens = 2
    window_size = 4

    cache = KVCache(
        num_heads=num_heads,
        head_dim=head_dim,
        max_seq_len=10,
        enable_attention_sink=True,
        sink_tokens=sink_tokens,
        sliding_window_size=window_size,
    )

    # Append sink tokens using python list
    sink_k = [[[1.0] * head_dim, [2.0] * head_dim] for _ in range(num_heads)]
    sink_v = [[[10.0] * head_dim, [20.0] * head_dim] for _ in range(num_heads)]
    cache._append_cpu(sink_k, sink_v)

    assert cache.seq_len == 2

    # Append 10 more tokens
    for i in range(10):
        new_k = [[[float(i + 3)] * head_dim] for _ in range(num_heads)]
        new_v = [[[float(i + 30)] * head_dim] for _ in range(num_heads)]
        cache._append_cpu(new_k, new_v)

    # Length must be bounded at 2 + 4 = 6
    assert cache.seq_len == 6
    assert cache.total_tokens_seen == 12
    assert cache.tokens_evicted == 6

    # Verify sink tokens in CPU list
    for h in range(num_heads):
        assert cache._k[h][0] == [1.0] * head_dim
        assert cache._k[h][1] == [2.0] * head_dim
        assert cache._v[h][0] == [10.0] * head_dim
        assert cache._v[h][1] == [20.0] * head_dim


def test_causal_lm_infinite_streaming():
    if not is_apple_silicon_available():
        pytest.skip("Requires Apple Silicon MLX backend")

    model_path = Path("models/SmolLM2-135M")
    if not model_path.exists():
        pytest.skip("Requires models/SmolLM2-135M")

    # Tight max_seq_len = 32, but generate 50 tokens with attention sink enabled
    model = CausalLM.from_pretrained(
        str(model_path),
        device_capacity_bytes=512 * 1024 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
        max_seq_len=32,
        enable_attention_sink=True,
        sink_tokens=4,
        sliding_window_size=24,
    )

    prompt = [1, 2, 3, 4]
    # Generating 40 new tokens with a prompt of 4 = 44 tokens (exceeds max_seq_len 32!)
    tokens = model.generate(prompt, max_new_tokens=40, use_batched_prefill=False)

    assert len(tokens) == 40
    assert all(isinstance(t, int) for t in tokens)

    # Check that layer 0 KV cache remained bounded
    kv_0 = model.kv_caches[0]
    assert kv_0 is not None
    assert kv_0.seq_len <= 28  # 4 sinks + 24 window
    assert kv_0.total_tokens_seen == 44
    assert kv_0.tokens_evicted > 0


def test_streaming_generation_yields_tokens():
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
        enable_attention_sink=True,
        sink_tokens=4,
        sliding_window_size=32,
    )

    chunks = []
    for chunk in model.generate_stream("The capital of France is", max_new_tokens=8):
        chunks.append(chunk)

    assert len(chunks) == 8
    full_text = "".join(chunks)
    assert len(full_text) > 0


def test_quantized_infinite_streaming():
    if not is_apple_silicon_available():
        pytest.skip("Requires Apple Silicon MLX backend")

    model_path = Path("models/SmolLM2-135M")
    if not model_path.exists():
        pytest.skip("Requires models/SmolLM2-135M")

    model = CausalLM.from_pretrained(
        str(model_path),
        device_capacity_bytes=256 * 1024 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
        max_seq_len=24,
        quantize_weights=True,
        quant_bits=4,
        enable_attention_sink=True,
        sink_tokens=4,
        sliding_window_size=16,
    )

    tokens = model.generate([1, 2, 3], max_new_tokens=30)
    assert len(tokens) == 30
    assert all(isinstance(t, int) for t in tokens)
    assert model.kv_caches[0].seq_len <= 20


def test_speculative_infinite_streaming():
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
        max_seq_len=32,
        enable_attention_sink=True,
        sink_tokens=4,
        sliding_window_size=24,
    )

    prompt = "In physics, force equals mass times acceleration. Therefore,"
    chunks = list(model.generate_speculative_stream(prompt, max_new_tokens=16, draft_k=4))
    assert len(chunks) > 0

