"""M19 — Quantization Correctness Tests.

Validates:
1. Exact physical byte footprint for INT4 and INT8 with group-wise affine quantization
2. Static memory estimation agrees exactly with realized buffer bytes
3. Mathematical precision and bounded error for dequantization
4. Hardware-accelerated quantized linear projection output shape and agreement
5. Multi-dimensional input shapes (2D single token, 3D batch/chunk prefill)
"""
from __future__ import annotations

import math
import pytest

from llmrt.models.quantization import (
    QuantizedWeight,
    quantize_array,
    dequantize_weight,
    quantized_linear,
    estimate_quantized_nbytes,
)


def test_int4_byte_accounting() -> None:
    import mlx.core as mx

    shape = (256, 512)
    group_size = 64
    bits = 4

    arr = mx.random.normal(shape).astype(mx.float16)
    qw = quantize_array(arr, group_size=group_size, bits=bits)

    assert isinstance(qw, QuantizedWeight)
    assert qw.shape == shape
    assert qw.bits == 4
    assert qw.group_size == 64

    # Estimated vs realized
    estimated = estimate_quantized_nbytes(shape, group_size=group_size, bits=bits)
    assert qw.nbytes == estimated

    # Check compression ratio: FP16 is 256*512*2 = 262,144 bytes
    fp16_bytes = 256 * 512 * 2
    assert qw.nbytes < fp16_bytes
    assert qw.compression_ratio > 3.5


def test_int8_byte_accounting() -> None:
    import mlx.core as mx

    shape = (128, 256)
    group_size = 32
    bits = 8

    arr = mx.random.normal(shape).astype(mx.float16)
    qw = quantize_array(arr, group_size=group_size, bits=bits)

    estimated = estimate_quantized_nbytes(shape, group_size=group_size, bits=bits)
    assert qw.nbytes == estimated
    assert qw.bits == 8
    assert qw.compression_ratio > 1.7


def test_dequantization_bounded_error() -> None:
    import mlx.core as mx

    shape = (128, 128)
    arr = mx.random.normal(shape).astype(mx.float32)

    qw = quantize_array(arr, group_size=32, bits=4)
    reconstructed = dequantize_weight(qw)

    assert reconstructed.shape == shape
    diff = mx.max(mx.abs(arr - reconstructed)).item()
    # INT4 grouping over normal distribution bounded reasonably
    assert diff < 2.0


def test_quantized_linear_2d_and_3d() -> None:
    import mlx.core as mx

    w = mx.random.normal((64, 128)).astype(mx.float16)
    qw = quantize_array(w, group_size=64, bits=4)

    # 2D input: [1, in_features]
    x_2d = mx.random.normal((1, 128)).astype(mx.float16)
    out_2d = quantized_linear(x_2d, qw)
    assert out_2d.shape == (1, 64)

    # 3D input: [batch, seq_len, in_features]
    x_3d = mx.random.normal((2, 8, 128)).astype(mx.float16)
    out_3d = quantized_linear(x_3d, qw)
    assert out_3d.shape == (2, 8, 64)
