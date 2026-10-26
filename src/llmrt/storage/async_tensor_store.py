from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
import logging
from pathlib import Path
from threading import Lock
from typing import Any

from llmrt.storage.manifest import ModelManifest, TensorRecord
from llmrt.storage.tensor_store import TensorStore

logger = logging.getLogger(__name__)


class AsyncTensorStore:
    """Asynchronous tensor storage API backed by a bounded thread pool and TensorStore.

    Supports reading by TensorRecord or tensor_id (str) if a manifest or lookup is available.
    Supports asynchronous reading via `await store.read(...)` and future-based prefetching
    via `future = store.prefetch(...)`.
    """

    def __init__(
        self,
        model_path: Path | str,
        manifest: ModelManifest | dict[str, TensorRecord] | None = None,
        max_workers: int = 4,
        store: TensorStore | None = None,
        io_delay_ms: float = 0.0,
        direct_io: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self._max_workers = max_workers
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="AsyncTensorStore"
        )
        self._store = store if store is not None else TensorStore(
            self.model_path, io_delay_ms=io_delay_ms, direct_io=direct_io
        )
        self._owns_store = store is None

        # Build tensor lookup index if manifest is provided
        self._tensor_index: dict[str, Any] = {}
        if manifest is not None:
            if hasattr(manifest, "tensors"):
                self._tensor_index = {t.name: t for t in manifest.tensors}
            elif isinstance(manifest, dict):
                self._tensor_index = dict(manifest)

        self._lock = Lock()
        self._is_closed = False
        self._stats: dict[str, int] = {
            "read_requests": 0,
            "read_success": 0,
            "read_errors": 0,
            "bytes_read": 0,
            "prefetch_submitted": 0,
        }

    def register_manifest(self, manifest: Any) -> None:
        """Register or update tensor manifest for resolving tensor IDs."""
        with self._lock:
            tensors = getattr(manifest, "tensors", manifest)
            for t in tensors:
                self._tensor_index[t.name] = t

    def get_record(self, tensor_id: str) -> Any | None:
        """Look up TensorRecord or TensorMetadata by name/id."""
        with self._lock:
            return self._tensor_index.get(tensor_id)

    def _resolve_tensor(self, tensor: Any) -> Any:
        if hasattr(tensor, "name") and (hasattr(tensor, "offset") or hasattr(tensor, "location")):
            return tensor
        if isinstance(tensor, str):
            with self._lock:
                record = self._tensor_index.get(tensor)
            if record is None:
                raise KeyError(f"Tensor '{tensor}' not found in manifest/index")
            return record
        raise TypeError(f"Expected str, TensorRecord, or TensorMetadata, got {type(tensor).__name__}")

    def _sync_read(self, record: TensorRecord) -> bytes:
        with self._lock:
            if self._is_closed:
                raise RuntimeError("AsyncTensorStore is closed")
            self._stats["read_requests"] += 1

        try:
            data = self._store.read(record)
            with self._lock:
                self._stats["read_success"] += 1
                self._stats["bytes_read"] += len(data)
            return data
        except Exception as e:
            with self._lock:
                self._stats["read_errors"] += 1
            logger.error("Error reading tensor %s: %s", record.name, e)
            raise

    async def read(self, tensor: str | TensorRecord) -> bytes:
        """Asynchronously read a tensor from storage using bounded thread executor."""
        record = self._resolve_tensor(tensor)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._sync_read, record)

    def prefetch(self, tensor: str | TensorRecord) -> Future[bytes]:
        """Submit a prefetch read returning a concurrent.futures.Future."""
        record = self._resolve_tensor(tensor)
        with self._lock:
            if self._is_closed:
                raise RuntimeError("AsyncTensorStore is closed")
            self._stats["prefetch_submitted"] += 1
        return self._executor.submit(self._sync_read, record)

    def read_sync(self, tensor: str | TensorRecord) -> bytes:
        """Synchronously read a tensor (convenience method)."""
        record = self._resolve_tensor(tensor)
        return self._sync_read(record)

    def stats(self) -> dict[str, int]:
        """Return a copy of storage statistics."""
        with self._lock:
            return dict(self._stats)

    def close(self) -> None:
        """Close executor and underlying store."""
        with self._lock:
            if self._is_closed:
                return
            self._is_closed = True

        self._executor.shutdown(wait=True)
        if self._owns_store:
            self._store.close()

    def __enter__(self) -> AsyncTensorStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
