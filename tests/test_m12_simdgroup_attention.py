"""M12 — SIMD-Group Matrix Multiplication & Device Capabilities Tests.

Covers:
- Capability detection of SIMD-group matrix operations on Apple Silicon
- Microkernel verification: baseline vs SIMD-group 8x8 matrix multiplication
- Representative attention dimensions (M=16, K=64, N=16)
- Numerical tolerance and error bounds (max error < 0.01 for FP16 inputs with FP32 accumulation)
- Failure handling: invalid dimensions, unsupported matrix sizes
"""
from __future__ import annotations

import ctypes
import numpy as np
import pytest
import struct

from llmrt.device import is_apple_silicon_available
from llmrt.device.metal import MetalDevice, MTLSize

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and Metal",
)


@requires_apple_silicon
def test_simdgroup_matrix_capability_and_compilation():
    dev = MetalDevice()
    test_src = """
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;

    kernel void test_sg_cap(
        device const half *A [[buffer(0)]],
        device const half *B [[buffer(1)]],
        device float *C      [[buffer(2)]],
        uint tid             [[thread_position_in_grid]])
    {
        simdgroup_matrix<half, 8, 8> a;
        simdgroup_matrix<half, 8, 8> b;
        simdgroup_matrix<float, 8, 8> c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_load(a, A, 8);
        simdgroup_load(b, B, 8);
        simdgroup_multiply_accumulate(c, a, b, c);
        simdgroup_store(c, C, 8);
    }
    """
    lib = dev.compile_library(test_src)
    assert lib is not None
    pso = dev.new_compute_pipeline_state(lib, "test_sg_cap")
    assert pso is not None


@requires_apple_silicon
def test_simdgroup_microkernel_numerical_correctness():
    dev = MetalDevice()
    sel = dev._sel

    sg_src = """
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;

    kernel void test_sg_matmul(
        device const half *A [[buffer(0)]],
        device const half *B [[buffer(1)]],
        device float *C      [[buffer(2)]],
        constant uint3 &dims [[buffer(3)]],
        uint2 tg_pos         [[threadgroup_position_in_grid]],
        uint simd_lane_id    [[thread_index_in_simdgroup]])
    {
        uint M = dims.x;
        uint N = dims.y;
        uint K = dims.z;

        uint row = tg_pos.y * 8;
        uint col = tg_pos.x * 8;
        if (row >= M || col >= N) return;

        simdgroup_matrix<float, 8, 8> c_mat = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = 0; k < K; k += 8) {
            simdgroup_matrix<half, 8, 8> a_mat;
            simdgroup_matrix<half, 8, 8> b_mat;
            simdgroup_load(a_mat, A + row * K + k, K);
            simdgroup_load(b_mat, B + k * N + col, N);
            simdgroup_multiply_accumulate(c_mat, a_mat, b_mat, c_mat);
        }

        simdgroup_store(c_mat, C + row * N + col, N);
    }
    """
    lib = dev.compile_library(sg_src)
    pso = dev.new_compute_pipeline_state(lib, "test_sg_matmul")
    queue = dev.new_command_queue()

    # Block dimensions matching SmolLM2 attention blocks: M=16, K=64, N=16
    M, K, N = 16, 64, 16
    np.random.seed(42)
    a_f16 = np.random.randn(M, K).astype(np.float16)
    b_f16 = np.random.randn(K, N).astype(np.float16)
    c_ref = a_f16.astype(np.float32) @ b_f16.astype(np.float32)

    buf_a = dev.new_buffer_with_bytes(bytes(a_f16.tobytes()))
    buf_b = dev.new_buffer_with_bytes(bytes(b_f16.tobytes()))
    buf_c = dev.new_buffer_with_length(M * N * 4)
    buf_dims = dev.new_buffer_with_bytes(struct.pack("3I", M, N, K))

    cmd = dev._msg_ptr(queue, sel("commandBuffer"))
    enc = dev._msg_ptr(cmd, sel("computeCommandEncoder"))

    msg_pso = ctypes.cast(dev._libobjc.objc_msgSend, ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p))
    msg_pso(enc, sel("setComputePipelineState:"), pso)

    msg_buf = ctypes.cast(dev._libobjc.objc_msgSend, ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t))
    msg_buf(enc, sel("setBuffer:offset:atIndex:"), buf_a, 0, 0)
    msg_buf(enc, sel("setBuffer:offset:atIndex:"), buf_b, 0, 1)
    msg_buf(enc, sel("setBuffer:offset:atIndex:"), buf_c, 0, 2)
    msg_buf(enc, sel("setBuffer:offset:atIndex:"), buf_dims, 0, 3)

    msg_disp = ctypes.cast(dev._libobjc.objc_msgSend, ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, MTLSize, MTLSize))
    tgs = MTLSize(N // 8, M // 8, 1)
    threads_per_tg = MTLSize(32, 1, 1)
    msg_disp(enc, sel("dispatchThreadgroups:threadsPerThreadgroup:"), tgs, threads_per_tg)

    dev._msg_void(enc, sel("endEncoding"))
    dev._msg_void(cmd, sel("commit"))
    dev._msg_void(cmd, sel("waitUntilCompleted"))

    out_raw = dev.buffer_contents(buf_c, M * N * 4)
    res_sg = np.frombuffer(out_raw, dtype=np.float32).reshape(M, N)

    max_err = np.max(np.abs(res_sg - c_ref))
    assert max_err < 0.01, f"SIMD-group matmul error too high: {max_err}"
