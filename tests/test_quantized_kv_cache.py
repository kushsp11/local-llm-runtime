"""Tests for Quantized Key-Value Cache (INT8 and INT4 Precision).

Verifies:
1. Memory savings: KVCache.resident_bytes reflects ~50% (INT8) and ~75% (INT4) footprint reduction.
2. Numerical correctness: dequantized tensors closely match unquantized FP16 states.
3. Truncation integrity: KVCache.truncate cleanly preserves prefix tokens when quantized.
4. Attention sinks compatibility: StreamingLLM sliding window evictions work seamlessly with quantized KV.
5. Managed KVBlock quantization and dequantization lifecycles.
6. Context window scaling in MLXModelAdapter and profile persistence.
"""
from __future__ import annotations

import math
from unittest.mock import MagicMock
import pytest

from llmrt.execution.kv_cache import KVCache, KVCacheError
from llmrt.execution.kv_manager import KVBlock, KVResidencyManager, KVResidencyState
from llmrt.models.quantization import QuantizedWeight
from llmrt.server.config import ServerConfig
from llmrt.server.settings import ModelSettings, SettingsManager


def test_kv_cache_quantize_8bit_unmanaged():
    """Verify 8-bit quantized KV cache reduces memory and dequantizes accurately."""
    try:
        import mlx.core as mx
    except ImportError:
        pytest.skip("MLX required for quantized KV cache tests")

    H, D = 4, 64
    cache = KVCache(num_heads=H, head_dim=D, max_seq_len=128, quantize_kv=True, kv_quant_bits=8, kv_quant_group_size=32)

    # Append 32 tokens
    k_in = mx.random.normal((H, 32, D)).astype(mx.float16)
    v_in = mx.random.normal((H, 32, D)).astype(mx.float16)
    cache.append(k_in, v_in)

    assert cache.seq_len == 32
    assert isinstance(cache._k, QuantizedWeight)
    assert isinstance(cache._v, QuantizedWeight)

    # Theoretical unquantized bytes: 2 * H * 32 * D * 2 bytes = 32,768 bytes
    unquant_bytes = 2 * H * 32 * D * 2
    assert cache.resident_bytes < unquant_bytes * 0.7  # Significant memory compression

    # Verify dequantized values match input within quantization tolerance
    k_out, v_out = cache.get()
    assert k_out.shape == (H, 32, D)
    assert v_out.shape == (H, 32, D)
    assert mx.allclose(k_in, k_out, atol=0.05)
    assert mx.allclose(v_in, v_out, atol=0.05)


def test_kv_cache_quantize_4bit_unmanaged():
    """Verify 4-bit quantized KV cache provides ~3x-4x memory reduction."""
    try:
        import mlx.core as mx
    except ImportError:
        pytest.skip("MLX required for quantized KV cache tests")

    H, D = 4, 64
    cache = KVCache(num_heads=H, head_dim=D, max_seq_len=128, quantize_kv=True, kv_quant_bits=4, kv_quant_group_size=32)

    k_in = mx.random.normal((H, 32, D)).astype(mx.float16)
    v_in = mx.random.normal((H, 32, D)).astype(mx.float16)
    cache.append(k_in, v_in)

    unquant_bytes = 2 * H * 32 * D * 2
    assert cache.resident_bytes < unquant_bytes * 0.4  # > 2.5x compression
    k_out, v_out = cache.get()
    assert k_out.shape == (H, 32, D)


def test_kv_cache_quantized_truncation():
    """Verify in-place truncation on a quantized KV cache preserves prefix values."""
    try:
        import mlx.core as mx
    except ImportError:
        pytest.skip("MLX required for quantized KV cache tests")

    H, D = 2, 32
    cache = KVCache(num_heads=H, head_dim=D, max_seq_len=64, quantize_kv=True, kv_quant_bits=8, kv_quant_group_size=32)

    k_in = mx.random.normal((H, 20, D)).astype(mx.float16)
    v_in = mx.random.normal((H, 20, D)).astype(mx.float16)
    cache.append(k_in, v_in)

    assert cache.seq_len == 20
    cache.truncate(10)
    assert cache.seq_len == 10

    k_out, v_out = cache.get()
    assert k_out.shape == (H, 10, D)
    assert mx.allclose(k_in[:, :10, :], k_out, atol=0.05)


def test_kv_cache_quantized_attention_sink():
    """Verify attention sinks with rolling sliding window operate on quantized KV cache."""
    try:
        import mlx.core as mx
    except ImportError:
        pytest.skip("MLX required for quantized KV cache tests")

    H, D = 2, 32
    cache = KVCache(
        num_heads=H,
        head_dim=D,
        max_seq_len=16,
        enable_attention_sink=True,
        sink_tokens=4,
        sliding_window_size=8,
        quantize_kv=True,
        kv_quant_bits=8,
        kv_quant_group_size=32,
    )

    # Append initial 4 sink tokens
    k_sink = mx.random.normal((H, 4, D)).astype(mx.float16)
    v_sink = mx.random.normal((H, 4, D)).astype(mx.float16)
    cache.append(k_sink, v_sink)
    assert cache.seq_len == 4

    # Incrementally append 12 tokens (total 16 > capacity 12)
    for _ in range(12):
        tok_k = mx.random.normal((H, 1, D)).astype(mx.float16)
        tok_v = mx.random.normal((H, 1, D)).astype(mx.float16)
        cache.append(tok_k, tok_v)

    assert cache.seq_len == 12  # 4 sink tokens + 8 window tokens
    assert cache.tokens_evicted == 4

    k_out, v_out = cache.get()
    assert k_out.shape == (H, 12, D)
    # Check that initial sink tokens are preserved
    assert mx.allclose(k_sink[:, :4, :], k_out[:, :4, :], atol=0.05)


def test_kv_block_quantize_and_dequantize():
    """Verify KVBlock quantize and dequantize lifecycles."""
    try:
        import mlx.core as mx
    except ImportError:
        pytest.skip("MLX required for quantized KV cache tests")

    block = KVBlock(
        block_id="b0",
        layer_idx=0,
        block_idx=0,
        start_pos=0,
        num_kv_heads=4,
        head_dim=64,
        block_size=16,
        dtype_str="float16",
    )
    block.token_count = 16
    block.k_device = mx.random.normal((4, 16, 64)).astype(mx.float16)
    block.v_device = mx.random.normal((4, 16, 64)).astype(mx.float16)

    orig_bytes = block.size_bytes
    block.quantize(bits=8, group_size=32)

    assert isinstance(block.k_device, QuantizedWeight)
    assert block.size_bytes < orig_bytes * 0.7

    block.dequantize()
    assert isinstance(block.k_device, mx.array)
    assert block.size_bytes == orig_bytes


def test_mlx_adapter_quantized_kv_budget_scaling():
    """Verify MLXModelAdapter scales effective context tokens when KV cache is quantized."""
    from llmrt.execution.mlx_adapter import MLXModelAdapter

    model = MagicMock()
    model.config = {
        "num_hidden_layers": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 32768,
    }

    # Baseline 16-bit unquantized adapter: 100 MB KV budget
    adapter_fp16 = MLXModelAdapter(
        "mock-model",
        model=model,
        tokenizer=MagicMock(),
        kv_budget_bytes=100 * 1024 * 1024,
        quantize_kv=False,
    )
    fp16_limit = adapter_fp16.effective_context_tokens

    # 8-bit quantized adapter: same 100 MB budget
    adapter_int8 = MLXModelAdapter(
        "mock-model",
        model=model,
        tokenizer=MagicMock(),
        kv_budget_bytes=100 * 1024 * 1024,
        quantize_kv=True,
        kv_quant_bits=8,
    )
    int8_limit = adapter_int8.effective_context_tokens

    assert fp16_limit is not None and int8_limit is not None
    # 8-bit quantization doubles the effective context capacity under the same budget
    assert int8_limit >= fp16_limit * 1.9


def test_settings_and_config_quantized_kv(tmp_path):
    """Verify ModelSettings and ServerConfig serialize and persist quantize_kv options."""
    settings = ModelSettings(
        budget_gb=2.0,
        kv_budget_mb=256.0,
        quantize_kv=True,
        kv_quant_bits=8,
        kv_quant_group_size=32,
    )
    s_dict = settings.to_dict()
    assert s_dict["quantize_kv"] is True
    assert s_dict["kv_quant_bits"] == 8

    restored = ModelSettings.from_dict(s_dict)
    assert restored.quantize_kv is True
    assert restored.kv_quant_bits == 8

    # Low memory default profile should have quantize_kv enabled in clean manager
    mgr = SettingsManager(config_path=tmp_path / "settings.json")
    low_mem = mgr.profiles["low_memory"]
    assert low_mem.defaults.quantize_kv is True

    # ServerConfig check
    cfg = ServerConfig(quantize_kv=True, kv_quant_bits=8)
    assert cfg.quantize_kv is True
    assert cfg.kv_quant_bits == 8
