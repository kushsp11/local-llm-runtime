from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any
import pytest

from llmrt.device.buffer import (
    DeviceBuffer,
    DeviceMemoryError,
    SimulatedDeviceBackend,
)
from llmrt.device.cache import DeviceCache, DeviceMemoryStats
from llmrt.device.manager import DeviceMemoryManager
from llmrt.execution.graph import ExecutionGraph
from llmrt.execution.planner import ExecutionPlanner
from llmrt.execution.dependency_planner import TensorDependencyPlanner
from llmrt.memory.cache import ByteLRUCache
from llmrt.memory.manager import MemoryManager
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.storage.manifest import TensorRecord
from tests.fixtures import create_llama_style_fixture
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.models.adapter import LlamaArchitectureAdapter


# ==========================================
# 1. Device Memory & Buffer Tests
# ==========================================

def test_device_buffer_attributes_and_touch():
    buf = DeviceBuffer(
        tensor_name="layer.0.weight",
        size_bytes=1024,
        data=b"X" * 1024,
    )
    assert buf.tensor_name == "layer.0.weight"
    assert buf.size_bytes == 1024
    assert buf.is_resident is True
    assert buf.is_pinned is False
    assert buf.is_in_flight is False

    t0 = buf.last_used_step
    time.sleep(0.005)
    buf.touch()
    assert buf.last_used_step > t0


def test_simulated_device_backend_transfer_latency():
    backend = SimulatedDeviceBackend(transfer_latency_ms=10.0)
    t0 = time.perf_counter()
    buf = backend.transfer_to_device("t1", b"HELLO")
    elapsed = (time.perf_counter() - t0) * 1000.0

    assert elapsed >= 9.0  # transfer took ~10ms
    assert buf.data == b"HELLO"
    assert buf.size_bytes == 5
    assert backend.transfer_count == 1
    assert backend.total_bytes_transferred == 5


# ==========================================
# 2. Device Cache Tests (Hard Budget & Eviction)
# ==========================================

def test_device_cache_allocation_and_hard_budget():
    """AC-03, AC-04: Bounded byte-based cache strictly enforcing used_bytes <= capacity."""
    capacity = 100
    cache = DeviceCache(capacity_bytes=capacity)
    assert cache.available_bytes == 100
    assert cache.used_bytes == 0

    b1 = DeviceBuffer("t1", size_bytes=40, data=b"1" * 40)
    b2 = DeviceBuffer("t2", size_bytes=50, data=b"2" * 50)
    cache.put(b1)
    cache.put(b2)

    assert cache.used_bytes == 90
    assert cache.available_bytes == 10
    assert cache.contains("t1") is True
    assert cache.contains("t2") is True

    # Allocating b3 (30 bytes) forces eviction of oldest (t1)
    b3 = DeviceBuffer("t3", size_bytes=30, data=b"3" * 30)
    cache.put(b3)

    assert cache.used_bytes == 80  # 50 + 30
    assert cache.used_bytes <= capacity
    assert cache.contains("t1") is False  # Evicted!
    assert cache.contains("t2") is True
    assert cache.contains("t3") is True
    assert cache.stats().evictions == 1


def test_device_cache_pinning_prevents_eviction():
    """AC-10: Pinned tensors cannot be evicted."""
    cache = DeviceCache(capacity_bytes=100)
    b1 = DeviceBuffer("t1", size_bytes=50, data=b"1" * 50)
    b2 = DeviceBuffer("t2", size_bytes=40, data=b"2" * 40)
    cache.put(b1)
    cache.put(b2)

    # Pin t1 (even though it's older than t2)
    cache.pin("t1")

    # Put b3 (30 bytes): needs 20 bytes freed. t1 cannot be evicted, so t2 must be evicted!
    b3 = DeviceBuffer("t3", size_bytes=30, data=b"3" * 30)
    cache.put(b3)

    assert cache.contains("t1") is True  # Pinned, kept!
    assert cache.contains("t2") is False  # Evicted!
    assert cache.contains("t3") is True
    assert cache.used_bytes <= 100


def test_device_cache_oom_when_no_eviction_candidate():
    """AC-04, AC-08: DeviceMemoryError when all buffers are pinned or single tensor exceeds capacity."""
    cache = DeviceCache(capacity_bytes=100)
    b1 = DeviceBuffer("t1", size_bytes=80, data=b"1" * 80)
    cache.put(b1)
    cache.pin("t1")

    b2 = DeviceBuffer("t2", size_bytes=50, data=b"2" * 50)
    with pytest.raises(DeviceMemoryError, match="no eligible.*could be evicted"):
        cache.put(b2)

    # Cache state remains intact and uncorrupted
    assert cache.used_bytes == 80
    assert cache.contains("t1") is True

    # Single tensor exceeds capacity entirely
    b_huge = DeviceBuffer("huge", size_bytes=150, data=b"H" * 150)
    with pytest.raises(DeviceMemoryError, match="exceeds total device capacity"):
        cache.put(b_huge)


# ==========================================
# 3. Host -> Device Staging & Async Transfers
# ==========================================

def test_device_manager_demand_and_async_staging():
    """AC-05, AC-06, AC-13: Asynchronous staging from host RAM to device."""
    backend = SimulatedDeviceBackend(transfer_latency_ms=5.0)
    dev_mgr = DeviceMemoryManager(capacity_bytes=1024, backend=backend, max_transfer_workers=2)

    assert dev_mgr.is_resident("t1") is False

    # 1. Async stage
    future = dev_mgr.stage_async("t1", host_data_supplier=lambda: b"PAYLOAD_T1", is_prefetch=True)
    assert future is not None
    assert dev_mgr.is_in_flight("t1") is True

    # 2. Duplicate suppression while in flight
    future_dup = dev_mgr.stage_async("t1", host_data_supplier=lambda: b"PAYLOAD_T1", is_prefetch=True)
    assert future_dup is future  # Same Future instance!
    assert dev_mgr.stats()["transfers"]["duplicate_requests"] == 1

    # 3. Wait for result
    buf = future.result(timeout=1.0)
    assert buf.tensor_name == "t1"
    assert buf.data == b"PAYLOAD_T1"
    assert dev_mgr.is_resident("t1") is True
    assert dev_mgr.is_in_flight("t1") is False

    # 4. Requesting already resident tensor returns immediately without new transfer
    buf2 = dev_mgr.get_buffer("t1")
    assert buf2 is buf
    assert dev_mgr.stats()["transfers"]["total_transfers"] == 1

    dev_mgr.close()


def test_device_manager_transfer_failure_recovery():
    """AC-11: Failure during transfer leaves no corrupted accounting or ghost reservations."""
    backend = SimulatedDeviceBackend(transfer_latency_ms=0.0, fail_transfers_for={"faulty_tensor"})
    dev_mgr = DeviceMemoryManager(capacity_bytes=1000, backend=backend)

    # Synchronous demand failure
    with pytest.raises(DeviceMemoryError, match="Simulated transfer failure"):
        dev_mgr.get_buffer("faulty_tensor", host_data_supplier=lambda: b"FAIL")

    assert dev_mgr.is_resident("faulty_tensor") is False
    assert dev_mgr.is_in_flight("faulty_tensor") is False
    assert dev_mgr.cache.used_bytes == 0
    assert dev_mgr.stats()["transfers"]["failed_transfers"] == 1

    # Subsequent valid transfer works cleanly
    buf = dev_mgr.get_buffer("ok_tensor", host_data_supplier=lambda: b"SUCCESS")
    assert buf.data == b"SUCCESS"
    assert dev_mgr.cache.used_bytes == len(b"SUCCESS")
    assert dev_mgr.is_resident("ok_tensor") is True

    dev_mgr.close()


def test_device_manager_concurrency():
    """Thread safety: concurrent prefetch and demand calls for multiple tensors."""
    backend = SimulatedDeviceBackend(transfer_latency_ms=2.0)
    dev_mgr = DeviceMemoryManager(capacity_bytes=10000, backend=backend, max_transfer_workers=4)

    def worker(name: str):
        return dev_mgr.get_buffer(name, host_data_supplier=lambda: (name.encode() * 10))

    with ThreadPoolExecutor(max_workers=8) as ex:
        # 16 tasks requesting only 4 unique tensors
        tasks = [f"tensor_{i % 4}" for i in range(16)]
        results = list(ex.map(worker, tasks))

    assert len(results) == 16
    for r in results:
        assert r.is_resident is True

    stats = dev_mgr.stats()
    # Exactly 4 unique transfers occurred
    assert stats["transfers"]["total_transfers"] == 4
    assert stats["cache"]["resident_tensors"] == 4
    assert dev_mgr.cache.used_bytes <= 10000

    dev_mgr.close()


# ==========================================
# 4. End-to-End Dependency-Aware Device Prefetch Integration
# ==========================================

def test_end_to_end_ssd_ram_device_hierarchy(tmp_path):
    """AC-06, AC-07, AC-14: Full hierarchy: SSD -> Host RAM -> Device Memory
    guided by execution graph dependencies."""
    model_path = tmp_path / "model.safetensors"
    create_llama_style_fixture(model_path, num_layers=2, hidden_dim=16, intermediate_dim=32)

    manifest = SafetensorsParser.parse_file(model_path)
    adapter = LlamaArchitectureAdapter()
    graph = adapter.build_execution_graph(manifest)
    plan = ExecutionPlanner.create_plan(graph)

    tensor_sizes = {t.name: t.nbytes for t in manifest.tensors}
    dep_planner = TensorDependencyPlanner(plan, max_lookahead_steps=3, tensor_sizes=tensor_sizes)

    # 1. Initialize complete 3-tier hierarchy
    with AsyncTensorStore(model_path, manifest=manifest, max_workers=2) as store:
        ram_budget = 128 * 1024
        device_budget = 64 * 1024  # Tight device budget
        backend = SimulatedDeviceBackend(transfer_latency_ms=2.0)
        dev_mgr = DeviceMemoryManager(capacity_bytes=device_budget, backend=backend, max_transfer_workers=2)

        memory = MemoryManager(
            store=store,
            ram_budget_bytes=ram_budget,
            manifest=manifest,
            device_manager=dev_mgr,
        )

        # 2. Trigger device prefetch from "embedding" step
        submitted = memory.prefetch_for_device(
            current_node_or_step="embedding",
            dependency_planner=dep_planner,
            lookahead=3,
        )
        assert submitted > 0

        # Wait for device transfers to settle
        dev_mgr.wait_all(timeout=2.0)

        # Upcoming tensors for layer 0 should now be resident in device memory!
        assert dev_mgr.is_resident("model.layers.0.input_layernorm.weight") is True
        assert dev_mgr.is_resident("model.layers.0.self_attn.q_proj.weight") is True

        # 3. Retrieve device buffer via memory manager
        dev_buf = memory.get_device_buffer("model.layers.0.input_layernorm.weight")
        assert dev_buf.is_resident is True
        assert len(dev_buf.data) == manifest.get_tensor("model.layers.0.input_layernorm.weight").nbytes

        # Memory budget invariant: peak device used <= budget
        assert dev_mgr.cache.used_bytes <= device_budget

        dev_mgr.close()


def test_correctness_independence_prefetch_on_vs_off(tmp_path):
    """AC-12: Prefetch ON vs OFF produces identical logical execution results."""
    model_path = tmp_path / "model.safetensors"
    create_llama_style_fixture(model_path, num_layers=2, hidden_dim=16, intermediate_dim=32)

    manifest = SafetensorsParser.parse_file(model_path)
    adapter = LlamaArchitectureAdapter()
    graph = adapter.build_execution_graph(manifest)
    plan = ExecutionPlanner.create_plan(graph)
    tensor_sizes = {t.name: t.nbytes for t in manifest.tensors}

    def execute_plan(enable_prefetch: bool) -> list[str]:
        execution_trace = []
        dep_planner = TensorDependencyPlanner(plan, max_lookahead_steps=3, tensor_sizes=tensor_sizes)

        with AsyncTensorStore(model_path, manifest=manifest, max_workers=2) as store:
            backend = SimulatedDeviceBackend(transfer_latency_ms=1.0)
            dev_mgr = DeviceMemoryManager(capacity_bytes=32 * 1024, backend=backend, max_transfer_workers=2)
            memory = MemoryManager(
                store=store,
                ram_budget_bytes=64 * 1024,
                manifest=manifest,
                device_manager=dev_mgr,
            )

            for step in plan.steps:
                if enable_prefetch:
                    memory.prefetch_for_device(step.node_name, dep_planner, lookahead=2)

                for tensor_name in step.required_tensors:
                    dev_buf = memory.get_device_buffer(tensor_name)
                    # Record execution signature
                    sig = f"{step.node_name}:{tensor_name}:{len(dev_buf.data)}"
                    execution_trace.append(sig)

            dev_mgr.close()
        return execution_trace

    trace_without = execute_plan(enable_prefetch=False)
    trace_with = execute_plan(enable_prefetch=True)

    assert trace_without == trace_with
    assert len(trace_without) > 0


# ==========================================
# 5. Validation Hardening Specific Tests
# ==========================================

def test_device_cache_internal_accounting_invariant():
    """VH-03, VH-04: Verify used_bytes + available_bytes == capacity_bytes continuously."""
    cache = DeviceCache(capacity_bytes=100)
    assert cache.used_bytes + cache.available_bytes == 100

    b1 = DeviceBuffer("t1", size_bytes=30, data=b"1" * 30)
    b2 = DeviceBuffer("t2", size_bytes=40, data=b"2" * 40)
    cache.put(b1)
    assert cache.used_bytes == 30
    assert cache.used_bytes + cache.available_bytes == 100
    assert cache.stats().peak_bytes == 30

    cache.put(b2)
    assert cache.used_bytes == 70
    assert cache.used_bytes + cache.available_bytes == 100
    assert cache.stats().peak_bytes == 70

    # Overwrite t1 with smaller buffer
    b1_smaller = DeviceBuffer("t1", size_bytes=10, data=b"1" * 10)
    cache.put(b1_smaller)
    assert cache.used_bytes == 50
    assert cache.used_bytes + cache.available_bytes == 100

    # Remove t2
    removed = cache.remove("t2")
    assert removed is not None
    assert cache.used_bytes == 10
    assert cache.used_bytes + cache.available_bytes == 100

    # Clear
    cache.clear()
    assert cache.used_bytes == 0
    assert cache.available_bytes == 100


def test_transfer_failure_and_subsequent_retry():
    """VH-08: Transfer failure leaves state clean and allows retry on same tensor."""
    backend = SimulatedDeviceBackend(transfer_latency_ms=0.0, fail_transfers_for={"flaky_tensor"})
    dev_mgr = DeviceMemoryManager(capacity_bytes=1000, backend=backend)

    # 1. First attempt fails
    with pytest.raises(DeviceMemoryError, match="Simulated transfer failure"):
        dev_mgr.get_buffer("flaky_tensor", host_data_supplier=lambda: b"DATA")

    assert dev_mgr.is_resident("flaky_tensor") is False
    assert dev_mgr.is_in_flight("flaky_tensor") is False
    assert dev_mgr.cache.used_bytes == 0
    assert dev_mgr.stats()["transfers"]["failed_transfers"] == 1

    # 2. Heal backend and retry the exact same tensor
    backend.fail_transfers_for.clear()
    buf = dev_mgr.get_buffer("flaky_tensor", host_data_supplier=lambda: b"DATA")
    assert buf.tensor_name == "flaky_tensor"
    assert buf.is_resident is True
    assert dev_mgr.cache.used_bytes == 4
    assert dev_mgr.stats()["transfers"]["total_transfers"] == 1
    assert dev_mgr.stats()["transfers"]["failed_transfers"] == 1

    dev_mgr.close()


def test_concurrent_multi_tensor_deduplication():
    """VH-07: Verify prefetch(A), prefetch(B), prefetch(A), prefetch(B) yields exactly 1 transfer each."""
    backend = SimulatedDeviceBackend(transfer_latency_ms=5.0)
    dev_mgr = DeviceMemoryManager(capacity_bytes=10000, backend=backend, max_transfer_workers=4)

    # Submit overlapping requests for A and B
    f_a1 = dev_mgr.stage_async("tA", host_data_supplier=lambda: b"A" * 100)
    f_b1 = dev_mgr.stage_async("tB", host_data_supplier=lambda: b"B" * 100)
    f_a2 = dev_mgr.stage_async("tA", host_data_supplier=lambda: b"A" * 100)
    f_b2 = dev_mgr.stage_async("tB", host_data_supplier=lambda: b"B" * 100)

    assert f_a1 is f_a2
    assert f_b1 is f_b2

    dev_mgr.wait_all(timeout=2.0)
    assert dev_mgr.is_resident("tA") is True
    assert dev_mgr.is_resident("tB") is True

    stats = dev_mgr.stats()
    assert stats["transfers"]["total_transfers"] == 2
    assert stats["transfers"]["prefetch_transfers"] == 2
    assert stats["transfers"]["duplicate_requests"] == 2
    assert stats["cache"]["resident_tensors"] == 2
    assert stats["cache"]["used_bytes"] == 200

    dev_mgr.close()


def test_device_working_set_stress_budget_invariants():
    """VH-03, VH-14: Device capacity = 8 MB, working set = 24 MB across continuous allocations."""
    cap = 8 * 1024 * 1024  # 8 MB
    t_size = 2 * 1024 * 1024  # 2 MB
    cache = DeviceCache(capacity_bytes=cap)

    # Allocate 12 tensors (24 MB total) sequentially
    for i in range(12):
        name = f"tensor_{i}"
        buf = DeviceBuffer(name, size_bytes=t_size, data=b"X" * 16)  # mock data payload
        cache.put(buf)
        # Continuous invariant check
        assert cache.used_bytes <= cap
        assert cache.used_bytes + cache.available_bytes == cap

    # At any time, exactly 4 tensors are resident (8 MB / 2 MB)
    assert len(cache.keys()) == 4
    # Oldest 8 tensors (0..7) were evicted
    for i in range(8):
        assert cache.contains(f"tensor_{i}") is False
    # Most recent 4 tensors (8..11) are resident
    for i in range(8, 12):
        assert cache.contains(f"tensor_{i}") is True

    st = cache.stats()
    assert st.evictions == 8
    assert st.allocations == 12
    assert st.peak_bytes == cap

