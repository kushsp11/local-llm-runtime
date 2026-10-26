import asyncio
from concurrent.futures import Future
import os
import tempfile
from pathlib import Path
import pytest

from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.storage.manifest import ModelManifest, TensorRecord


def create_test_file(path: Path, records: list[TensorRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for r in records:
            f.seek(r.offset)
            f.write(f"DATA_{r.name}".encode().ljust(r.nbytes, b"\x00"))


@pytest.fixture
def test_env(tmp_path: Path):
    model_file = tmp_path / "model.bin"
    records = [
        TensorRecord(name=f"tensor_{i}", offset=i * 1024, nbytes=1024, dtype="bytes", shape=(1024,), layer=i)
        for i in range(8)
    ]
    create_test_file(model_file, records)
    manifest = ModelManifest(name="test_model", source="test", tensors=records)
    return model_file, manifest, records


def test_async_tensor_store_sync_read(test_env):
    model_file, manifest, records = test_env
    with AsyncTensorStore(model_file, manifest=manifest, max_workers=2) as store:
        data = store.read_sync(records[0])
        assert len(data) == 1024
        assert data.startswith(b"DATA_tensor_0")

        # Read by name string
        data_by_name = store.read_sync("tensor_1")
        assert len(data_by_name) == 1024
        assert data_by_name.startswith(b"DATA_tensor_1")

        stats = store.stats()
        assert stats["read_requests"] == 2
        assert stats["read_success"] == 2
        assert stats["bytes_read"] == 2048


def test_async_tensor_store_await_read(test_env):
    async def _run():
        model_file, manifest, records = test_env
        store = AsyncTensorStore(model_file, manifest=manifest, max_workers=2)
        try:
            data = await store.read("tensor_2")
            assert len(data) == 1024
            assert data.startswith(b"DATA_tensor_2")

            stats = store.stats()
            assert stats["read_requests"] == 1
            assert stats["read_success"] == 1
        finally:
            store.close()

    asyncio.run(_run())


def test_async_tensor_store_prefetch(test_env):
    model_file, manifest, records = test_env
    with AsyncTensorStore(model_file, manifest=manifest, max_workers=2) as store:
        future = store.prefetch("tensor_3")
        assert isinstance(future, Future)
        data = future.result(timeout=2.0)
        assert len(data) == 1024
        assert data.startswith(b"DATA_tensor_3")

        stats = store.stats()
        assert stats["prefetch_submitted"] == 1
        assert stats["read_success"] == 1


def test_async_tensor_store_missing_tensor(test_env):
    model_file, manifest, records = test_env
    with AsyncTensorStore(model_file, manifest=manifest, max_workers=2) as store:
        with pytest.raises(KeyError):
            store.read_sync("nonexistent_tensor")

        missing_rec = TensorRecord(
            name="missing", offset=9999999, nbytes=1024, dtype="bytes", shape=(1024,)
        )
        with pytest.raises(IOError):
            store.read_sync(missing_rec)

        stats = store.stats()
        assert stats["read_errors"] == 1


def test_async_tensor_store_concurrent_reads(test_env):
    async def _run():
        model_file, manifest, records = test_env
        store = AsyncTensorStore(model_file, manifest=manifest, max_workers=4)
        try:
            tasks = [store.read(f"tensor_{i}") for i in range(8)]
            results = await asyncio.gather(*tasks)
            assert len(results) == 8
            for i, res in enumerate(results):
                assert res.startswith(f"DATA_tensor_{i}".encode())

            stats = store.stats()
            assert stats["read_requests"] == 8
            assert stats["read_success"] == 8
            assert stats["bytes_read"] == 8 * 1024
        finally:
            store.close()

    asyncio.run(_run())


def test_async_tensor_store_shutdown(test_env):
    model_file, manifest, records = test_env
    store = AsyncTensorStore(model_file, manifest=manifest, max_workers=2)
    store.close()

    with pytest.raises(RuntimeError, match="closed"):
        store.read_sync("tensor_0")

    with pytest.raises(RuntimeError, match="closed"):
        store.prefetch("tensor_0")
