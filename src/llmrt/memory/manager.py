from __future__ import annotations

import logging
from threading import Lock
from typing import Sequence

from llmrt.device.buffer import DeviceBuffer
from llmrt.device.manager import DeviceMemoryManager
from llmrt.memory.cache import ByteLRUCache
from llmrt.prefetch.engine import PrefetchEngine
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.storage.manifest import ModelManifest, TensorRecord
from llmrt.storage.tensor_store import TensorStore

logger = logging.getLogger(__name__)


class MemoryManager:
    """Coordinates tensor retrieval across RAM cache, device memory, and SSD storage.

    Distinguishes and tracks:
    - SSD read (direct read when missed in cache)
    - RAM cache hit (retrieved from RAM cache)
    - Prefetch (submitted to prefetch engine)
    - Prefetch hit (retrieved from RAM cache after being populated by prefetch)
    - Device staging and residency
    """

    def __init__(
        self,
        store: TensorStore | AsyncTensorStore,
        ram_budget_bytes: int,
        prefetch_engine: PrefetchEngine | None = None,
        manifest: ModelManifest | dict[str, TensorRecord] | None = None,
        device_manager: DeviceMemoryManager | None = None,
        packed_registry: Any | None = None,
    ) -> None:
        self.store = store
        self.ram = ByteLRUCache(ram_budget_bytes)
        self.prefetch_engine = prefetch_engine
        self.device = device_manager
        self.packed_registry = packed_registry

        # Track which keys were placed into RAM via prefetching so we can count prefetch hits
        self._prefetched_keys: set[str] = set()
        self._lock = Lock()

        # Build tensor lookup index if manifest is provided
        self._tensor_index: dict[str, Any] = {}
        if manifest is not None:
            if hasattr(manifest, "tensors"):
                self._tensor_index = {t.name: t for t in manifest.tensors}
            elif isinstance(manifest, dict):
                self._tensor_index = dict(manifest)

        # Wire up prefetch_engine callback if configured
        if self.prefetch_engine is not None:
            self.prefetch_engine._on_complete = self._on_prefetch_completed

        self._stats: dict[str, int] = {
            "requests": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "prefetch_hits": 0,
            "prefetch_waits": 0,
            "ssd_reads": 0,
            "bytes_read": 0,
        }
        self.access_log: list[dict[str, Any]] = []

    def _on_prefetch_completed(self, name: str, data: bytes) -> None:
        with self._lock:
            self._prefetched_keys.add(name)

    def register_manifest(self, manifest: Any) -> None:
        """Register or update tensor manifest for resolving string tensor IDs."""
        with self._lock:
            tensors = getattr(manifest, "tensors", manifest)
            for t in tensors:
                self._tensor_index[t.name] = t

    def _resolve_tensor(self, tensor: Any) -> Any:
        if hasattr(tensor, "name") and (hasattr(tensor, "offset") or hasattr(tensor, "location")):
            return tensor
        if isinstance(tensor, str):
            with self._lock:
                record = self._tensor_index.get(tensor)
            if record is not None:
                return record
            # Check packed weight registry
            if self.packed_registry is not None and self.packed_registry.has(tensor):
                packed_meta = self.packed_registry.get(tensor)
                return packed_meta.to_tensor_metadata()
            # Try asking store if store is AsyncTensorStore
            if isinstance(self.store, AsyncTensorStore):
                record = self.store.get_record(tensor)
                if record is not None:
                    return record
            raise KeyError(f"Tensor '{tensor}' not found in manifest/index")
        raise TypeError(f"Expected str, TensorRecord, or TensorMetadata, got {type(tensor).__name__}")

    def get(self, tensor: str | TensorRecord) -> bytes:
        """Retrieve tensor bytes from RAM cache or SSD storage (or synthesize if packed).

        If the tensor is currently in-flight in the prefetch engine, get() waits for it.
        """
        record = self._resolve_tensor(tensor)
        name = record.name

        with self._lock:
            self._stats["requests"] += 1

        waited = False
        # Check if prefetch is in-flight; if so, wait for it to complete
        if self.prefetch_engine is not None and self.prefetch_engine.is_in_flight(name):
            waited = True
            with self._lock:
                self._stats["prefetch_waits"] += 1
            self.prefetch_engine.wait_for(name)

        # Check RAM cache
        cached = self.ram.get(name)
        if cached is not None:
            source = "ram_cache"
            with self._lock:
                self._stats["cache_hits"] += 1
                if name in self._prefetched_keys:
                    self._stats["prefetch_hits"] += 1
                    source = "prefetch"
                    self._prefetched_keys.discard(name)

            if self.prefetch_engine is not None:
                self.prefetch_engine.mark_consumed(name, waited=waited)

            access_event = {
                "tensor_id": name,
                "source": source,
                "prefetch_requested": source == "prefetch" or waited,
                "prefetch_completed_before_consume": source == "prefetch" and not waited,
                "prefetch_waited": waited,
                "status": "prefetch_useful" if (source == "prefetch" and not waited) else ("prefetch_too_late" if waited else "ram_cache_hit"),
            }
            with self._lock:
                self.access_log.append(access_event)

            return cached

        # Check if packed tensor
        if self.packed_registry is not None and self.packed_registry.has(name):
            with self._lock:
                self._stats["cache_misses"] += 1
            data = self.packed_registry.synthesize_bytes(name, host_reader=self.get)
            with self._lock:
                self.access_log.append({
                    "tensor_id": name,
                    "source": "packed_synthesis",
                    "prefetch_requested": False,
                    "prefetch_completed_before_consume": False,
                    "prefetch_waited": False,
                    "status": "packed_synthesis",
                })
            self.ram.put(name, data)
            return data

        # Cache miss -> direct SSD read
        with self._lock:
            self._stats["cache_misses"] += 1

        if isinstance(self.store, AsyncTensorStore):
            data = self.store.read_sync(record)
        else:
            data = self.store.read(record)

        with self._lock:
            self._stats["ssd_reads"] += 1
            self._stats["bytes_read"] += len(data)
            self._prefetched_keys.discard(name)
            self.access_log.append({
                "tensor_id": name,
                "source": "synchronous_ssd",
                "prefetch_requested": False,
                "prefetch_completed_before_consume": False,
                "prefetch_waited": False,
                "status": "synchronous_ssd",
            })

        self.ram.put(name, data)
        return data

    def prefetch(self, tensors: Sequence[str | TensorRecord] | str | TensorRecord) -> None:
        """Prefetch one or more tensors.

        If a prefetch_engine is attached, uses async prefetching.
        Otherwise falls back to synchronous prefetching for backwards compatibility.
        """
        if isinstance(tensors, (str, TensorRecord)):
            tensor_list: Sequence[str | TensorRecord] = [tensors]
        else:
            tensor_list = tensors

        if self.prefetch_engine is not None:
            self.prefetch_engine.prefetch_many(tensor_list)
        else:
            for t in tensor_list:
                record = self._resolve_tensor(t)
                if not self.ram.contains(record.name):
                    self.get(record)

    def prefetch_for_node(
        self,
        current_node_or_step: str | int,
        dependency_planner: Any | None = None,
        lookahead: int | None = None,
        available_bytes: int | None = None,
    ) -> int:
        """Execute graph-aware prefetch for the current node/step via prefetch_engine."""
        if self.prefetch_engine is None:
            return 0
        return self.prefetch_engine.prefetch_for_node(
            current_node_or_step=current_node_or_step,
            dependency_planner=dependency_planner,
            lookahead=lookahead,
            available_bytes=available_bytes,
        )

    def get_device_buffer(self, tensor: str | TensorRecord) -> DeviceBuffer:
        """Retrieve a device-resident buffer for the tensor.

        If a DeviceMemoryManager is configured:
        - If already on device, returns immediately (device cache hit).
        - If transfer is in-flight, waits for completion.
        - Otherwise, retrieves host data (via RAM cache or SSD) and stages to device.
        """
        record = self._resolve_tensor(tensor)
        name = record.name

        if self.device is None:
            raise RuntimeError("No DeviceMemoryManager configured on MemoryManager")

        # Staging supplier: pulls data from RAM cache (or SSD if missed)
        def host_supplier() -> bytes:
            return self.get(record)

        return self.device.get_buffer(name, host_data_supplier=host_supplier)

    def prefetch_for_device(
        self,
        current_node_or_step: str | int | None = None,
        dependency_planner: Any = None,
        lookahead: int | None = None,
        candidates: Sequence[str] | None = None,
    ) -> int:
        """Stage upcoming tensors to device memory based on execution graph dependencies or explicit candidate list.

        1. Queries upcoming candidates using the dependency planner or uses explicit candidates.
        2. Filters out tensors already resident in device memory.
        3. Constrains lookahead by remaining device cache headroom.
        4. Submits async host->device transfers.
        """
        if self.device is None:
            return 0

        target_candidates: list[str] = []
        if candidates is not None:
            target_candidates = list(candidates)
        else:
            planner = dependency_planner
            if planner is None and self.prefetch_engine is not None:
                planner = self.prefetch_engine.dependency_planner

            if planner is not None and current_node_or_step is not None:
                avail = self.device.cache.available_bytes
                target_candidates = planner.get_prefetch_candidates(
                    current_step=current_node_or_step,
                    lookahead=lookahead,
                    cache=self.device.cache,
                    available_bytes=avail,
                )

        submitted = 0
        for cand_name in target_candidates:
            if not self.device.is_resident(cand_name) and not self.device.is_in_flight(cand_name):
                # Ensure data is in host RAM (or prefetched into host RAM)
                rec = self._resolve_tensor(cand_name)
                # Submit device staging async
                fut = self.device.stage_async(
                    cand_name,
                    host_data_supplier=lambda r=rec: self.get(r),
                    is_prefetch=True,
                )
                if fut is not None:
                    submitted += 1

        return submitted

    @property
    def stats(self) -> dict[str, int]:
        """Expose stats dict maintaining backwards compatibility while supporting new metrics."""
        with self._lock:
            return dict(self._stats)

    def full_stats(self) -> dict[str, Any]:
        """Expose comprehensive stats combining memory manager, RAM cache, prefetch, device, and store."""
        with self._lock:
            m_stats = dict(self._stats)
        result: dict[str, Any] = {
            "memory": m_stats,
            "cache": self.ram.stats(),
        }
        if self.prefetch_engine is not None:
            result["prefetch"] = self.prefetch_engine.stats()
        if self.device is not None:
            result["device"] = self.device.stats()
        if hasattr(self.store, "stats"):
            result["store"] = self.store.stats()
        return result
