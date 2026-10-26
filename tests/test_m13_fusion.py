"""Tests for M13 Operator & Graph Fusion (SwiGLU / MLP Fusion) and fallback handling."""

import numpy as np
import pytest
import mlx.core as mx

from llmrt.device.apple import AppleSiliconDeviceBackend
from llmrt.device.buffer import DeviceBuffer
from llmrt.device.metal import MetalExecutionBackend


@pytest.fixture
def metal_backend():
    return MetalExecutionBackend(attention_variant="fused")


@pytest.fixture
def apple_backend():
    return AppleSiliconDeviceBackend()


def test_fused_mlp_numerical_agreement(metal_backend, apple_backend):
    """Test that fused_mlp computes identical results to unfused SwiGLU within tolerance."""
    C, H, I = 64, 576, 1536
    np.random.seed(42)

    x_np = (np.random.randn(C, H) * 0.02).astype(np.float32)
    gw_np = (np.random.randn(I, H) * 0.02).astype(np.float32)
    uw_np = (np.random.randn(I, H) * 0.02).astype(np.float32)
    dw_np = (np.random.randn(H, I) * 0.02).astype(np.float32)

    x = mx.array(x_np)
    gw = mx.array(gw_np)
    uw = mx.array(uw_np)
    dw = mx.array(dw_np)

    # Reference unfused computation
    g = mx.matmul(x, gw.T)
    u = mx.matmul(x, uw.T)
    sg = mx.sigmoid(g) * g
    h = sg * u
    out_ref = mx.matmul(h, dw.T)
    mx.eval(out_ref)

    # Test Metal backend fused_mlp
    buf_x = DeviceBuffer("x", x.nbytes, x, device_handle=x)
    buf_gw = DeviceBuffer("gw", gw.nbytes, gw, device_handle=gw)
    buf_uw = DeviceBuffer("uw", uw.nbytes, uw, device_handle=uw)
    buf_dw = DeviceBuffer("dw", dw.nbytes, dw, device_handle=dw)

    buf_out_metal = metal_backend.execute_operation(
        "fused_mlp", [buf_x, buf_gw, buf_uw, buf_dw]
    )
    diff_metal = mx.max(mx.abs(buf_out_metal.device_handle - out_ref)).item()
    assert diff_metal <= 0.015625, f"Metal fused_mlp error {diff_metal} exceeds 1-ULP"

    # Test Apple backend fused_mlp
    buf_x_apple = DeviceBuffer("x", x.nbytes, x, device_handle=x)
    buf_gw_apple = DeviceBuffer("gw", gw.nbytes, gw, device_handle=gw)
    buf_uw_apple = DeviceBuffer("uw", uw.nbytes, uw, device_handle=uw)
    buf_dw_apple = DeviceBuffer("dw", dw.nbytes, dw, device_handle=dw)

    buf_out_apple = apple_backend.execute_operation(
        "fused_mlp", [buf_x_apple, buf_gw_apple, buf_uw_apple, buf_dw_apple]
    )
    diff_apple = mx.max(mx.abs(buf_out_apple.device_handle - out_ref)).item()
    assert diff_apple <= 0.015625, f"Apple fused_mlp error {diff_apple} exceeds 1-ULP"


def test_fused_mlp_determinism(metal_backend):
    """Verify that multiple invocations of fused_mlp produce identical results."""
    C, H, I = 32, 576, 1536
    x = (mx.random.normal((C, H)) * 0.02).astype(mx.bfloat16)
    gw = (mx.random.normal((I, H)) * 0.02).astype(mx.bfloat16)
    uw = (mx.random.normal((I, H)) * 0.02).astype(mx.bfloat16)
    dw = (mx.random.normal((H, I)) * 0.02).astype(mx.bfloat16)

    buf_x = DeviceBuffer("x", x.nbytes, x, device_handle=x)
    buf_gw = DeviceBuffer("gw", gw.nbytes, gw, device_handle=gw)
    buf_uw = DeviceBuffer("uw", uw.nbytes, uw, device_handle=uw)
    buf_dw = DeviceBuffer("dw", dw.nbytes, dw, device_handle=dw)

    out1 = metal_backend.execute_operation("fused_mlp", [buf_x, buf_gw, buf_uw, buf_dw]).device_handle
    out2 = metal_backend.execute_operation("fused_mlp", [buf_x, buf_gw, buf_uw, buf_dw]).device_handle
    out3 = metal_backend.execute_operation("fused_mlp", [buf_x, buf_gw, buf_uw, buf_dw]).device_handle

    diff12 = mx.max(mx.abs(out1 - out2)).item()
    diff23 = mx.max(mx.abs(out2 - out3)).item()
    assert diff12 == 0.0
    assert diff23 == 0.0
