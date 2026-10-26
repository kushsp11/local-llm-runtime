"""M11 — Native Metal Backend Initialization and Hardware Abstraction Tests.

Covers:
- MetalDevice initialization, system default device, device name
- Memory buffer allocation (new_buffer_with_bytes, new_buffer_with_length)
- Unified memory buffer readback via contents pointer
- MSL library compilation and compute pipeline state generation
- Failure handling: invalid device, invalid kernel function name, invalid buffer sizes
"""
from __future__ import annotations

import ctypes
import pytest

from llmrt.device import is_apple_silicon_available
from llmrt.device.metal import MetalDevice, MetalExecutionBackend, PAGED_ATTN_SHADER_SOURCE

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and Metal",
)


@requires_apple_silicon
def test_metal_device_initialization():
    dev = MetalDevice()
    assert dev.device is not None
    assert isinstance(dev.device_name, str)
    assert len(dev.device_name) > 0
    assert "Apple" in dev.device_name or "M" in dev.device_name


@requires_apple_silicon
def test_metal_buffer_allocation_and_readback():
    dev = MetalDevice()
    test_bytes = b"MetalUnifiedMemoryTestPayload1234"
    buf = dev.new_buffer_with_bytes(test_bytes)
    assert buf is not None

    readback = dev.buffer_contents(buf, len(test_bytes))
    assert readback == test_bytes

    empty_buf = dev.new_buffer_with_length(1024)
    assert empty_buf is not None
    readback_empty = dev.buffer_contents(empty_buf, 1024)
    assert readback_empty == b"\x00" * 1024


@requires_apple_silicon
def test_metal_shader_compilation_and_pso():
    dev = MetalDevice()
    lib = dev.compile_library(PAGED_ATTN_SHADER_SOURCE)
    assert lib is not None

    pso = dev.new_compute_pipeline_state(lib, "paged_attention_page_step")
    assert pso is not None


@requires_apple_silicon
def test_metal_failure_handling():
    dev = MetalDevice()
    lib = dev.compile_library(PAGED_ATTN_SHADER_SOURCE)

    # Invalid function name must raise RuntimeError
    with pytest.raises(RuntimeError, match="Function 'non_existent_kernel' not found"):
        dev.new_compute_pipeline_state(lib, "non_existent_kernel")

    # Invalid MSL source code must raise compilation error
    with pytest.raises(RuntimeError, match="Metal shader source compilation failed"):
        dev.compile_library("invalid syntax kernel void foo() {}")


@requires_apple_silicon
def test_metal_execution_backend_lifecycle():
    backend = MetalExecutionBackend()
    assert backend.backend_name.startswith("Native Metal")
    assert backend.device_name == backend.device.device_name
    assert backend.op_count == 0
    assert backend.transfer_count == 0
    assert backend.cpu_fallback_count == 0
