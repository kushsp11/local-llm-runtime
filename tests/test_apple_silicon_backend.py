"""Tests for M3C Apple Silicon Real Device Backend Integration.

Verifies:
- Hardware and framework availability detection
- Real allocation, H2D, D2H roundtrip and data correctness
- Real device tensor operation (vector add and matrix multiplication)
- Error handling on invalid/unsupported operations
- Hardware gating (@pytest.mark.apple_silicon / skip conditions)
- End-to-end integration: Safetensors -> AsyncTensorStore -> Host RAM -> DeviceMemoryManager -> AppleSiliconBackend
- M3B simulated backend regression compatibility
"""
from __future__ import annotations

import os
import pytest

from llmrt.device import (
    AppleSiliconDeviceBackend,
    DeviceBuffer,
    DeviceCache,
    DeviceMemoryError,
    DeviceMemoryManager,
    SimulatedDeviceBackend,
    get_apple_silicon_device_info,
    is_apple_silicon_available,
)
from llmrt.execution.dependency_planner import TensorDependencyPlanner
from llmrt.execution.planner import ExecutionPlanner
from llmrt.memory.manager import MemoryManager
from llmrt.models.adapter import LlamaArchitectureAdapter
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.storage.async_tensor_store import AsyncTensorStore
from tests.fixtures import create_llama_style_fixture

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and MLX installed",
)


def test_apple_silicon_device_discovery():
    """AC-08: Safe device and hardware discovery reporting."""
    info = get_apple_silicon_device_info()
    assert isinstance(info, dict)
    assert "platform" in info
    assert "architecture" in info
    assert "backend" in info
    assert "available" in info

    if is_apple_silicon_available():
        assert info["available"] is True
        assert info["architecture"] == "arm64"
        assert info["platform"] == "Darwin"
        assert info["framework_version"] != "unknown"
        assert info["unified_memory_bytes"] is not None
        assert info["unified_memory_bytes"] > 0


@requires_apple_silicon
def test_apple_backend_real_allocation_and_roundtrip():
    """AC-02, AC-03, AC-04, AC-05: Real MLX allocation, H2D transfer, D2H readback and byte equality."""
    backend = AppleSiliconDeviceBackend()

    # Create deterministic test bytes
    test_data = b"ABCDEF1234567890" * 64  # 1024 bytes
    tensor_name = "test_tensor"

    # 1. Host -> Device
    buf = backend.transfer_to_device(tensor_name, test_data)
    assert buf.tensor_name == tensor_name
    assert buf.size_bytes == len(test_data)
    assert buf.is_resident is True
    assert buf.device_handle is not None

    # Check MLX array properties
    import mlx.core as mx
    assert isinstance(buf.device_handle, mx.array)
    assert buf.device_handle.nbytes == len(test_data)

    # 2. Device -> Host
    readback = backend.transfer_to_host(buf)
    assert isinstance(readback, bytes)
    assert len(readback) == len(test_data)
    assert readback == test_data  # Exact byte equality!


@requires_apple_silicon
def test_apple_backend_real_device_operations_correctness():
    """AC-06, AC-07: Real device tensor operations (vector add & matmul) match reference results."""
    import mlx.core as mx
    backend = AppleSiliconDeviceBackend()

    # 1. Test vector addition
    # Create two float32 vectors of length 4: [1.0, 2.0, 3.0, 4.0] and [10.0, 20.0, 30.0, 40.0]
    import struct
    vec_a = struct.pack("4f", 1.0, 2.0, 3.0, 4.0)
    vec_b = struct.pack("4f", 10.0, 20.0, 30.0, 40.0)

    buf_a = backend.transfer_to_device("vec_a", vec_a)
    buf_b = backend.transfer_to_device("vec_b", vec_b)

    # Interpret as float32
    buf_a.device_handle = buf_a.device_handle.view(mx.float32)
    buf_b.device_handle = buf_b.device_handle.view(mx.float32)

    out_add = backend.execute_operation("vector_add", [buf_a, buf_b], output_name="vec_sum")
    assert out_add.is_resident is True

    # Readback
    out_bytes = backend.transfer_to_host(out_add)
    floats_out = struct.unpack("4f", out_bytes)
    assert floats_out == (11.0, 22.0, 33.0, 44.0)

    # 2. Test 2D matrix multiplication: 2x2 @ 2x2
    # A = [[1, 2], [3, 4]], B = [[5, 6], [7, 8]]
    # C = A @ B = [[19, 22], [43, 50]]
    mat_a = struct.pack("4f", 1.0, 2.0, 3.0, 4.0)
    mat_b = struct.pack("4f", 5.0, 6.0, 7.0, 8.0)

    buf_ma = backend.transfer_to_device("mat_a", mat_a)
    buf_mb = backend.transfer_to_device("mat_b", mat_b)
    buf_ma.device_handle = buf_ma.device_handle.view(mx.float32).reshape((2, 2))
    buf_mb.device_handle = buf_mb.device_handle.view(mx.float32).reshape((2, 2))

    out_matmul = backend.execute_operation("matmul", [buf_ma, buf_mb], output_name="mat_prod")
    out_mat_bytes = backend.transfer_to_host(out_matmul)
    mat_res = struct.unpack("4f", out_mat_bytes)
    assert mat_res == (19.0, 22.0, 43.0, 50.0)


@requires_apple_silicon
def test_apple_backend_error_handling():
    """AC-10, AC-18: Real backend error handling and clean exceptions."""
    backend = AppleSiliconDeviceBackend()

    # Unsupported operation
    buf = backend.transfer_to_device("t1", b"1234")
    with pytest.raises(DeviceMemoryError, match="Unsupported operation 'invalid_op'"):
        backend.execute_operation("invalid_op", [buf])

    # Insufficient inputs
    with pytest.raises(DeviceMemoryError, match="requires at least 2 input buffers"):
        backend.execute_operation("vector_add", [buf])


@requires_apple_silicon
def test_real_apple_device_memory_manager_budget():
    """AC-09: M3B DeviceMemoryManager and hard budget enforcement with real Apple backend."""
    backend = AppleSiliconDeviceBackend()
    # Configure tight 100 KB device budget
    capacity = 100 * 1024
    dev_mgr = DeviceMemoryManager(capacity_bytes=capacity, backend=backend, max_transfer_workers=2)

    # Transfer three 40 KB tensors (120 KB total -> requires eviction of tensor 1)
    payload_40k = b"X" * (40 * 1024)
    dev_mgr.get_buffer("t1", host_data_supplier=lambda: payload_40k)
    assert dev_mgr.is_resident("t1") is True
    assert dev_mgr.cache.used_bytes == 40 * 1024

    dev_mgr.get_buffer("t2", host_data_supplier=lambda: payload_40k)
    assert dev_mgr.is_resident("t2") is True
    assert dev_mgr.cache.used_bytes == 80 * 1024

    # Adding t3 must evict t1
    dev_mgr.get_buffer("t3", host_data_supplier=lambda: payload_40k)
    assert dev_mgr.is_resident("t3") is True
    assert dev_mgr.is_resident("t1") is False  # Evicted!
    assert dev_mgr.is_resident("t2") is True
    assert dev_mgr.cache.used_bytes <= capacity
    assert dev_mgr.cache.stats().evictions == 1

    dev_mgr.close()


@requires_apple_silicon
def test_end_to_end_m3a_m3b_apple_silicon_integration(tmp_path):
    """AC-12, AC-13: Full real integration chain:
    Safetensors file -> ModelManifest -> Storage -> RAM -> DeviceMemoryManager -> AppleSiliconBackend -> MLX Array
    """
    model_path = tmp_path / "test_model.safetensors"
    create_llama_style_fixture(model_path, num_layers=2, hidden_dim=16, intermediate_dim=32)

    manifest = SafetensorsParser.parse_file(model_path)
    adapter = LlamaArchitectureAdapter()
    graph = adapter.build_execution_graph(manifest)
    plan = ExecutionPlanner.create_plan(graph)

    tensor_sizes = {t.name: t.nbytes for t in manifest.tensors}
    dep_planner = TensorDependencyPlanner(plan, max_lookahead_steps=2, tensor_sizes=tensor_sizes)

    # 1. Initialize real 3-tier hierarchy with AppleSiliconDeviceBackend
    backend = AppleSiliconDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=64 * 1024, backend=backend, max_transfer_workers=2)

    with AsyncTensorStore(model_path, manifest=manifest, max_workers=2) as store:
        memory = MemoryManager(
            store=store,
            ram_budget_bytes=128 * 1024,
            manifest=manifest,
            device_manager=dev_mgr,
        )

        # 2. Dependency-aware prefetch targeting Apple Silicon
        submitted = memory.prefetch_for_device(
            current_node_or_step="embedding",
            dependency_planner=dep_planner,
            lookahead=2,
        )
        assert submitted > 0

        dev_mgr.wait_all(timeout=2.0)

        # 3. Retrieve real device buffer
        target_name = "model.layers.0.input_layernorm.weight"
        dev_buf = memory.get_device_buffer(target_name)
        assert dev_buf.is_resident is True

        import mlx.core as mx
        assert isinstance(dev_buf.device_handle, mx.array)

        # Verify exact byte equality with physical Safetensors storage payload
        raw_storage_bytes = store.read_sync(target_name)
        readback_bytes = backend.transfer_to_host(dev_buf)
        assert readback_bytes == raw_storage_bytes

        dev_mgr.close()


def test_m3b_simulated_backend_regression_still_works():
    """AC-01, AC-11: Verify SimulatedDeviceBackend remains 100% operational for non-Apple or CI environments."""
    sim_backend = SimulatedDeviceBackend(transfer_latency_ms=1.0)
    dev_mgr = DeviceMemoryManager(capacity_bytes=1000, backend=sim_backend)

    buf = dev_mgr.get_buffer("mock_tensor", host_data_supplier=lambda: b"TEST_SIM")
    assert buf.tensor_name == "mock_tensor"
    assert buf.is_resident is True
    assert buf.data == b"TEST_SIM"
    assert dev_mgr.cache.used_bytes == len(b"TEST_SIM")

    dev_mgr.close()


@requires_apple_silicon
def test_apple_silicon_synchronization_correctness():
    """Rule 7: Synchronization correctness proving stage_async() completion boundary and data integrity."""
    import mlx.core as mx
    backend = AppleSiliconDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=1024 * 1024, backend=backend, max_transfer_workers=2)

    # 1. Asynchronous staging with explicit event/future completion
    payload = b"SYNC_TEST_PAYLOAD_" * 64
    fut = dev_mgr.stage_async("t_sync", host_data_supplier=lambda: payload, is_prefetch=True)
    assert fut is not None

    # Wait explicitly on future completion boundary
    buf = fut.result(timeout=2.0)
    backend.synchronize()

    assert buf.tensor_name == "t_sync"
    assert buf.is_resident is True
    assert isinstance(buf.device_handle, mx.array)

    # Underlying data is ready and byte-identical
    readback = backend.transfer_to_host(buf)
    assert readback == payload

    # 2. Dependent device operation immediately following stage_async completion
    # Prepare second buffer
    payload_b = b"SYNC_TEST_PAYLOAD_" * 64
    fut_b = dev_mgr.stage_async("t_sync_b", host_data_supplier=lambda: payload_b, is_prefetch=True)
    assert fut_b is not None
    buf_b = fut_b.result(timeout=2.0)
    backend.synchronize()

    # Both ready: execute dependent vector_add
    # Convert view to uint8 elements
    buf.device_handle = buf.device_handle.view(mx.uint8)
    buf_b.device_handle = buf_b.device_handle.view(mx.uint8)
    out_buf = backend.execute_operation("vector_add", [buf, buf_b], output_name="out_sync")
    backend.synchronize()

    out_bytes = backend.transfer_to_host(out_buf)
    expected_bytes = bytes((a + b) % 256 for a, b in zip(payload, payload_b))
    assert out_bytes == expected_bytes

    dev_mgr.close()


@requires_apple_silicon
def test_apple_silicon_eviction_safety_under_active_operation():
    """Rule 8: In-flight and pinned buffers cannot be evicted during active operations or cache pressure."""
    backend = AppleSiliconDeviceBackend()
    capacity = 100 * 1024  # 100 KB budget
    dev_mgr = DeviceMemoryManager(capacity_bytes=capacity, backend=backend, max_transfer_workers=2)

    payload_40k = b"A" * (40 * 1024)
    # Stage Buffer A (40 KB)
    buf_a = dev_mgr.get_buffer("tensor_a", host_data_supplier=lambda: payload_40k)
    assert dev_mgr.is_resident("tensor_a") is True

    # Pin Buffer A (simulating active operation referencing tensor_a)
    assert dev_mgr.pin_buffer("tensor_a") is True
    assert buf_a.is_pinned is True

    # Stage Buffer B (40 KB) -> used = 80 KB
    buf_b = dev_mgr.get_buffer("tensor_b", host_data_supplier=lambda: payload_40k)
    assert dev_mgr.is_resident("tensor_b") is True
    assert dev_mgr.cache.used_bytes == 80 * 1024

    # Trigger cache pressure: allocate Buffer C (40 KB) -> needs 20 KB freed
    # tensor_a is older than tensor_b, but tensor_a is PINNED.
    # Therefore, tensor_b MUST be evicted, and tensor_a MUST remain protected!
    buf_c = dev_mgr.get_buffer("tensor_c", host_data_supplier=lambda: payload_40k)
    assert dev_mgr.is_resident("tensor_a") is True  # Protected!
    assert dev_mgr.is_resident("tensor_b") is False  # Evicted!
    assert dev_mgr.is_resident("tensor_c") is True  # Staged!
    assert dev_mgr.cache.used_bytes == 80 * 1024
    assert dev_mgr.cache.used_bytes <= capacity

    # Unpin tensor_a (simulating operation completion)
    assert dev_mgr.unpin_buffer("tensor_a") is True
    assert buf_a.is_pinned is False

    # Now tensor_a is eligible for eviction. Adding Buffer D (40 KB) should evict tensor_a
    buf_d = dev_mgr.get_buffer("tensor_d", host_data_supplier=lambda: payload_40k)
    assert dev_mgr.is_resident("tensor_a") is False  # Now successfully evicted!
    assert dev_mgr.is_resident("tensor_c") is True
    assert dev_mgr.is_resident("tensor_d") is True
    assert dev_mgr.cache.used_bytes <= capacity

    dev_mgr.close()


@requires_apple_silicon
def test_apple_silicon_multi_tier_budget_enforcement():
    """Rule 9: Verify logical device budget holds across tiny, medium, and normal configurations."""
    backend = AppleSiliconDeviceBackend()

    budgets = [
        ("tiny", 32 * 1024, 8 * 1024),          # 32 KB capacity, 8 KB chunks
        ("medium", 256 * 1024, 64 * 1024),       # 256 KB capacity, 64 KB chunks
        ("normal", 4 * 1024 * 1024, 1024 * 1024) # 4 MB capacity, 1 MB chunks
    ]

    for label, capacity, chunk_size in budgets:
        dev_mgr = DeviceMemoryManager(capacity_bytes=capacity, backend=backend, max_transfer_workers=2)
        payload = b"Z" * chunk_size

        # Sequentially stage 6 chunks (total 6 * chunk_size > capacity)
        for i in range(6):
            t_name = f"{label}_tensor_{i}"
            dev_mgr.get_buffer(t_name, host_data_supplier=lambda: payload)
            # Invariant: used_bytes <= capacity at every step
            assert dev_mgr.cache.used_bytes <= capacity, f"Budget violated in {label}: {dev_mgr.cache.used_bytes} > {capacity}"

        # Final assertions
        stats = dev_mgr.stats()
        assert stats["cache"]["used_bytes"] <= capacity
        assert stats["cache"]["evictions"] > 0
        assert stats["cache"]["peak_bytes"] <= capacity
        dev_mgr.close()
