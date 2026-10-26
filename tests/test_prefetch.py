import time
from pathlib import Path
import pytest

from llmrt.memory.cache import ByteLRUCache
from llmrt.memory.manager import MemoryManager
from llmrt.prefetch.engine import PrefetchEngine
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.storage.manifest import ModelManifest, TensorRecord


def create_fixture_file(path: Path, records: list[TensorRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for r in records:
            f.seek(r.offset)
            f.write(f"PAYLOAD_{r.name}".encode().ljust(r.nbytes, b"\x00"))


@pytest.fixture
def prefetch_env(tmp_path: Path):
    model_file = tmp_path / "model.bin"
    records = [
        TensorRecord(
            name=f"layer_{i}",
            offset=i * 2048,
            nbytes=2048,
            dtype="bytes",
            shape=(2048,),
            layer=i,
        )
        for i in range(16)
    ]
    create_fixture_file(model_file, records)
    manifest = ModelManifest(name="test_layers", source="fixture", tensors=records)
    store = AsyncTensorStore(model_file, manifest=manifest, max_workers=2)
    cache = ByteLRUCache(capacity_bytes=32 * 1024)
    engine = PrefetchEngine(store=store, cache=cache, max_queue_size=4, max_workers=2)
    return model_file, manifest, records, store, cache, engine


def test_single_prefetch(prefetch_env):
    _, _, records, store, cache, engine = prefetch_env
    try:
        submitted = engine.prefetch("layer_0")
        assert submitted is True

        engine.wait_for("layer_0", timeout=2.0)
        data = cache.get("layer_0")
        assert data is not None
        assert data.startswith(b"PAYLOAD_layer_0")

        stats = engine.stats()
        assert stats["requests"] == 1
        assert stats["submitted"] == 1
        assert stats["completed"] == 1
        assert stats["failed"] == 0
        assert stats["bytes_prefetched"] == 2048
    finally:
        engine.shutdown()
        store.close()


def test_multiple_prefetches(prefetch_env):
    _, _, records, store, cache, engine = prefetch_env
    try:
        submitted = engine.prefetch_many(["layer_1", "layer_2", "layer_3"])
        assert submitted == 3

        engine.wait_all(timeout=2.0)
        assert cache.get("layer_1") is not None
        assert cache.get("layer_2") is not None
        assert cache.get("layer_3") is not None

        stats = engine.stats()
        assert stats["submitted"] == 3
        assert stats["completed"] == 3
        assert stats["bytes_prefetched"] == 3 * 2048
    finally:
        engine.shutdown()
        store.close()


def test_duplicate_prefetch_suppression(prefetch_env):
    _, _, records, store, cache, engine = prefetch_env
    try:
        # Submit first prefetch
        sub1 = engine.prefetch("layer_4")
        # Immediately submit duplicate while in-flight or before completion
        sub2 = engine.prefetch("layer_4")

        engine.wait_for("layer_4", timeout=2.0)

        # After completed, submitting again should be suppressed (by cache hit)
        sub3 = engine.prefetch("layer_4")

        assert sub1 is True
        assert sub2 is False or sub3 is False

        stats = engine.stats()
        assert stats["duplicate_requests"] + stats["cache_hits"] >= 1
    finally:
        engine.shutdown()
        store.close()


def test_cache_hit_suppression(prefetch_env):
    _, _, records, store, cache, engine = prefetch_env
    try:
        # Pre-populate cache directly
        cache.put("layer_5", b"ALREADY_IN_CACHE")

        submitted = engine.prefetch("layer_5")
        assert submitted is False

        stats = engine.stats()
        assert stats["requests"] == 1
        assert stats["submitted"] == 0
        assert stats["cache_hits"] == 1
    finally:
        engine.shutdown()
        store.close()


def test_failed_prefetch(prefetch_env):
    _, _, records, store, cache, engine = prefetch_env
    try:
        # Attempt to prefetch a non-existent tensor
        submitted = engine.prefetch("layer_nonexistent")
        # Depending on submission vs execution timing, wait for completion / failure
        engine.wait_all(timeout=2.0)

        stats = engine.stats()
        assert stats["failed"] >= 1
    finally:
        engine.shutdown()
        store.close()


def test_bounded_queue(tmp_path: Path):
    model_file = tmp_path / "model.bin"
    records = [
        TensorRecord(name=f"layer_{i}", offset=i * 512, nbytes=512, dtype="bytes", shape=(512,))
        for i in range(20)
    ]
    create_fixture_file(model_file, records)
    manifest = ModelManifest(name="test_bounded", source="fixture", tensors=records)
    store = AsyncTensorStore(model_file, manifest=manifest, max_workers=1)
    cache = ByteLRUCache(capacity_bytes=32 * 1024)
    # Queue size of 2
    engine = PrefetchEngine(store=store, cache=cache, max_queue_size=2, max_workers=1)
    try:
        # Flood prefetch
        results = [engine.prefetch(f"layer_{i}") for i in range(10)]
        stats = engine.stats()
        # Some should be dropped due to bounded queue
        assert stats["queue_full_drops"] > 0
    finally:
        engine.shutdown()
        store.close()


def test_prefetch_shutdown(prefetch_env):
    _, _, records, store, cache, engine = prefetch_env
    engine.shutdown()
    submitted = engine.prefetch("layer_0")
    assert submitted is False
    store.close()


def test_integration_prefetch_memory_manager(tmp_path: Path):
    """Integration test verifying:
    prefetch tensor -> wait -> memory.get(tensor) -> verify RAM cache hit -> verify no 2nd SSD read.
    """
    model_file = tmp_path / "model.bin"
    records = [
        TensorRecord(name=f"layer_{i}", offset=i * 1024, nbytes=1024, dtype="bytes", shape=(1024,))
        for i in range(4)
    ]
    create_fixture_file(model_file, records)
    manifest = ModelManifest(name="test_integ", source="fixture", tensors=records)

    store = AsyncTensorStore(model_file, manifest=manifest, max_workers=2)
    cache = ByteLRUCache(capacity_bytes=10 * 1024)
    engine = PrefetchEngine(store=store, cache=cache, max_queue_size=8, max_workers=2)
    memory = MemoryManager(store=store, ram_budget_bytes=10 * 1024, prefetch_engine=engine, manifest=manifest)
    # Point engine to memory's cache for consistency
    engine.cache = memory.ram

    try:
        # Baseline check: direct memory.get of layer_0
        data0 = memory.get("layer_0")
        assert data0.startswith(b"PAYLOAD_layer_0")
        assert memory.stats["cache_misses"] == 1
        assert memory.stats["ssd_reads"] == 1
        assert memory.stats["cache_hits"] == 0
        assert memory.stats["prefetch_hits"] == 0

        # Prefetch layer_1
        memory.prefetch("layer_1")
        # Wait for prefetch to finish
        engine.wait_all(timeout=2.0)

        # Now get layer_1 from memory
        initial_ssd_reads = memory.stats["ssd_reads"]
        data1 = memory.get("layer_1")
        assert data1.startswith(b"PAYLOAD_layer_1")

        # Verify RAM cache hit and no additional SSD read
        assert memory.stats["ssd_reads"] == initial_ssd_reads
        assert memory.stats["cache_hits"] == 1
        assert memory.stats["prefetch_hits"] == 1

        # Check full stats
        full = memory.full_stats()
        assert full["memory"]["prefetch_hits"] == 1
        assert full["prefetch"]["completed"] == 1
    finally:
        engine.shutdown()
        store.close()


def test_prefetch_telemetry_and_accounting(tmp_path: Path):
    model_file = tmp_path / "model.bin"
    records = [
        TensorRecord(name=f"layer_{i}", offset=i * 1024, nbytes=1024, dtype="bytes", shape=(1024,))
        for i in range(5)
    ]
    create_fixture_file(model_file, records)
    manifest = ModelManifest(name="test_telemetry", source="fixture", tensors=records)

    store = AsyncTensorStore(model_file, manifest=manifest, max_workers=2)
    cache = ByteLRUCache(capacity_bytes=10 * 1024)
    engine = PrefetchEngine(store=store, cache=cache, max_queue_size=8, max_workers=2)
    memory = MemoryManager(store=store, ram_budget_bytes=10 * 1024, prefetch_engine=engine, manifest=manifest)
    engine.cache = memory.ram

    try:
        # Case 1: Prefetch completed before consume -> prefetch_useful
        memory.prefetch("layer_0")
        engine.wait_all(timeout=2.0)
        assert engine.stats()["unused"] == 1
        memory.get("layer_0")
        assert engine.stats()["consumed"] == 1
        assert engine.stats()["unused"] == 0

        # Case 2: Prefetch unused (prefetch layer_1 and layer_2, but only consume layer_1)
        memory.prefetch(["layer_1", "layer_2"])
        engine.wait_all(timeout=2.0)
        memory.get("layer_1")
        assert engine.stats()["unused"] == 1  # layer_2 is unused

        # Case 3: In-flight wait / too late
        # We start prefetching layer_3 and immediately call get("layer_3")
        memory.prefetch("layer_3")
        memory.get("layer_3")

        # Case 4: Synchronous SSD read (layer_4 never prefetched)
        memory.get("layer_4")

        # Verify access log entries
        log = memory.access_log
        assert len(log) == 4
        assert log[0]["tensor_id"] == "layer_0" and log[0]["status"] == "prefetch_useful"
        assert log[1]["tensor_id"] == "layer_1" and log[1]["status"] == "prefetch_useful"
        assert log[2]["tensor_id"] == "layer_3" and log[2]["source"] == "prefetch"
        assert log[3]["tensor_id"] == "layer_4" and log[3]["source"] == "synchronous_ssd"
    finally:
        engine.shutdown()
        store.close()
