"""M14 Tests: RMSNorm + GEMM Fusion."""
import pytest
import mlx.core as mx

from llmrt.device import is_apple_silicon_available
from llmrt.device.apple import AppleSiliconDeviceBackend
from llmrt.device.metal import MetalExecutionBackend
from llmrt.device.buffer import DeviceBuffer

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware",
)


@requires_apple_silicon
def test_rmsnorm_qkv_fusion_apple_silicon_backend():
    backend = AppleSiliconDeviceBackend()
    S, in_dim, out_dim = 64, 576, 960

    x = mx.random.normal((S, in_dim), dtype=mx.bfloat16)
    gamma = mx.random.normal((in_dim,), dtype=mx.bfloat16)
    Wqkv = mx.random.normal((out_dim, in_dim), dtype=mx.bfloat16)

    # Reference unfused
    norm_ref = x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + 1e-5) * gamma
    y_ref = mx.matmul(norm_ref, Wqkv.T)

    buf_x = DeviceBuffer("x", x.nbytes, x, True, 0.0, False, False, x)
    buf_gamma = DeviceBuffer("gamma", gamma.nbytes, gamma, True, 0.0, False, False, gamma)
    buf_w = DeviceBuffer("w", Wqkv.nbytes, Wqkv, True, 0.0, False, False, Wqkv)

    fused_buf = backend.execute_operation("fused_rmsnorm_qkv", [buf_x, buf_gamma, buf_w], eps=1e-5)
    y_fused = fused_buf.device_handle

    diff = mx.max(mx.abs(y_ref - y_fused)).item()
    assert diff <= 0.015625, f"Fused RMSNorm+QKV diff {diff} exceeded 1-ULP"


@requires_apple_silicon
def test_rmsnorm_qkv_fusion_metal_backend():
    backend = MetalExecutionBackend()
    S, in_dim, out_dim = 64, 576, 960

    x = mx.random.normal((S, in_dim), dtype=mx.bfloat16)
    gamma = mx.random.normal((in_dim,), dtype=mx.bfloat16)
    Wqkv = mx.random.normal((out_dim, in_dim), dtype=mx.bfloat16)

    norm_ref = x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + 1e-5) * gamma
    y_ref = mx.matmul(norm_ref, Wqkv.T)

    buf_x = DeviceBuffer("x", x.nbytes, x, True, 0.0, False, False, x)
    buf_gamma = DeviceBuffer("gamma", gamma.nbytes, gamma, True, 0.0, False, False, gamma)
    buf_w = DeviceBuffer("w", Wqkv.nbytes, Wqkv, True, 0.0, False, False, Wqkv)

    fused_buf = backend.execute_operation("fused_rmsnorm_qkv", [buf_x, buf_gamma, buf_w], eps=1e-5)
    y_fused = fused_buf.device_handle

    diff = mx.max(mx.abs(y_ref - y_fused)).item()
    assert diff <= 0.015625, f"Metal Fused RMSNorm+QKV diff {diff} exceeded 1-ULP"
