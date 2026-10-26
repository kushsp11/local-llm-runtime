"""M14 Tests: Single Packed QKV Projection & Numerical Equivalence."""
import math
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
@pytest.mark.parametrize("S", [32, 64, 128, 256])
def test_packed_qkv_numerical_equivalence_fp32_and_bf16(S):
    backend = AppleSiliconDeviceBackend()
    in_dim = 576
    q_rows = 576
    k_rows = 192
    v_rows = 192
    packed_rows = q_rows + k_rows + v_rows

    for dtype in [mx.float32, mx.bfloat16]:
        scale = 0.02
        x = (mx.random.normal((S, in_dim)) * scale).astype(dtype)
        Wq = (mx.random.normal((q_rows, in_dim)) * scale).astype(dtype)
        Wk = (mx.random.normal((k_rows, in_dim)) * scale).astype(dtype)
        Wv = (mx.random.normal((v_rows, in_dim)) * scale).astype(dtype)
        Wqkv = mx.concatenate([Wq, Wk, Wv], axis=0)

        # Baseline: 3 separate GEMMs
        y_q = mx.matmul(x, Wq.T)
        y_k = mx.matmul(x, Wk.T)
        y_v = mx.matmul(x, Wv.T)

        # Packed: 1 GEMM + Slice
        y_packed = mx.matmul(x, Wqkv.T)
        pack_q = y_packed[..., :q_rows]
        pack_k = y_packed[..., q_rows : q_rows + k_rows]
        pack_v = y_packed[..., q_rows + k_rows :]

        diff_q = mx.max(mx.abs(y_q - pack_q)).item()
        diff_k = mx.max(mx.abs(y_k - pack_k)).item()
        diff_v = mx.max(mx.abs(y_v - pack_v)).item()

        tol = 1e-4 if dtype == mx.float32 else 0.015625
        assert diff_q <= tol, f"Q diff {diff_q} exceeded tol {tol} for {dtype}"
        assert diff_k <= tol, f"K diff {diff_k} exceeded tol {tol} for {dtype}"
        assert diff_v <= tol, f"V diff {diff_v} exceeded tol {tol} for {dtype}"


@requires_apple_silicon
def test_packed_qkv_operation_dispatch():
    backend = AppleSiliconDeviceBackend()
    x = mx.random.normal((16, 576), dtype=mx.bfloat16)
    Wqkv = mx.random.normal((960, 576), dtype=mx.bfloat16)

    buf_x = DeviceBuffer("x", x.nbytes, x, True, 0.0, False, False, x)
    buf_w = DeviceBuffer("w", Wqkv.nbytes, Wqkv, True, 0.0, False, False, Wqkv)

    out_buf = backend.execute_operation("packed_qkv", [buf_x, buf_w])
    assert out_buf.device_handle.shape == (16, 960)
    assert out_buf.device_handle.dtype == mx.bfloat16
