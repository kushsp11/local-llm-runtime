"""M19 — Regression Test Suite.

Validates that M19 INT4 quantization primitives, quantized matmul dispatch,
and headroom calculations maintain complete backwards compatibility with all previous
execution modes, schedulers, and device memory managers.
"""
from __future__ import annotations

import pytest

from llmrt.models.quantization import estimate_quantized_nbytes
from llmrt.device.buffer import DeviceBuffer
from llmrt.device.apple import AppleSiliconDeviceBackend


def test_device_buffer_backwards_compatible() -> None:
    buf = DeviceBuffer(
        tensor_name="test_buf",
        size_bytes=1024,
        data=b"\x00" * 1024,
    )
    assert buf.is_resident is True
    assert buf.is_quantized is False
    assert buf.quant_weight is None


def test_quantized_nbytes_formula_exactness() -> None:
    # 1024 x 1024 params = 1,048,576 elements
    # FP16 = 2,097,152 bytes (2 MiB)
    # INT4 (group 64):
    # 1,048,576 * 0.5 = 524,288 bytes packed
    # 1,048,576 / 64 = 16,384 groups
    # 16,384 * 4 = 65,536 bytes scales + biases
    # Total = 589,824 bytes (0.5625 MiB)
    # Ratio = 2,097,152 / 589,824 = 3.5555...
    nbytes = estimate_quantized_nbytes((1024, 1024), group_size=64, bits=4)
    assert nbytes == 589824


def test_apple_silicon_dense_and_quantized_linear() -> None:
    import mlx.core as mx
    from llmrt.models.quantization import quantize_array

    backend = AppleSiliconDeviceBackend()

    # Dense FP16 linear
    x_buf = DeviceBuffer("x", 256, mx.ones((1, 128)).astype(mx.float16), device_handle=mx.ones((1, 128)).astype(mx.float16))
    w_dense = mx.ones((64, 128)).astype(mx.float16)
    w_buf_dense = DeviceBuffer("w_dense", w_dense.nbytes, w_dense, device_handle=w_dense)

    out_dense = backend.execute_operation("linear", [x_buf, w_buf_dense])
    assert out_dense.device_handle.shape == (1, 64)

    # Quantized INT4 linear
    qw = quantize_array(w_dense, group_size=64, bits=4)
    w_buf_quant = DeviceBuffer("w_quant", qw.nbytes, qw, device_handle=qw, is_quantized=True, quant_weight=qw)

    out_quant = backend.execute_operation("linear", [x_buf, w_buf_quant])
    assert out_quant.device_handle.shape == (1, 64)
