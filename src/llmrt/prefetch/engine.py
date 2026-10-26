from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import logging
from threading import Lock
from typing import Any, Callable, Sequence

from llmrt.memory.cache import ByteLRUCache
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.storage.manifest import TensorRecord

logger = logging.getLogger(__name__)


class PrefetchEngine:
    """Predictive/proactive prefetch engine for tensor stores.

    Maintains a bounded prefetch queue, avoids duplicate in-flight prefetches,
    avoids prefetching tensors already present in the RAM cache, prevents unbounded
    memory growth, tracks pending/in-flight/completed/failed operations, and exposes statistics.
    """

    def __init__(
        self,
        store: AsyncTensorStore,
        cache: ByteLRUCache,
        max_queue_size: int = 32,
        max_workers: int = 2,
        on_complete: Callable[[str, bytes], None] | None = None,
    ) -> None:
        self.store = store
        self.cache = cache
        self.max_queue_size = max_queue_size
        self._max_workers = max_workers
        self._on_complete = on_complete

        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="PrefetchEngine"
        )
        self._lock = Lock()
        self._is_closed = False

        # In-flight and pending futures: tensor_name -> Future[bytes]
        self._in_flight: dict[str, Future[bytes]] = {}
        # Set of tensor keys currently queued or active in prefetch
        self._active_keys: set[str] = set()
        # Set of tensor keys completed by prefetch but not yet consumed
        self._completed_unconsumed: set[str] = set()

        self._stats: dict[str, int] = {
            "requests": 0,
            "submitted": 0,
            "completed": 0,
            "cache_hits": 0,
            "duplicate_requests": 0,
            "failed": 0,
            "queue_full_drops": 0,
            "bytes_prefetched": 0,
            "consumed": 0,
            "waited": 0,
            "too_late": 0,
            "unused": 0,
        }

    def _get_tensor_name(self, tensor: str | TensorRecord) -> str:
        if isinstance(tensor, str):
            return tensor
        if isinstance(tensor, TensorRecord):
            return tensor.name
        raise TypeError(f"Expected str or TensorRecord, got {type(tensor).__name__}")

    def prefetch(self, tensor: str | TensorRecord) -> bool:
        """Submit a single tensor for prefetching.

        Returns True if submitted, False if skipped (due to cache hit, duplicate,
        full queue, or closed engine).
        """
        name = self._get_tensor_name(tensor)

        with self._lock:
            if self._is_closed:
                return False
            self._stats["requests"] += 1

            # 1. Avoid prefetching tensors already present in RAM cache
            if self.cache.get(name) is not None:
                self._stats["cache_hits"] += 1
                return False

            # 2. Avoid duplicate prefetches if already in-flight or active
            if name in self._active_keys:
                self._stats["duplicate_requests"] += 1
                return False

            # 3. Maintain bounded prefetch queue
            if len(self._active_keys) >= self.max_queue_size:
                self._stats["queue_full_drops"] += 1
                logger.warning("Prefetch queue full (%d items); dropping %s", self.max_queue_size, name)
                return False

            self._active_keys.add(name)
            self._stats["submitted"] += 1

        # Submit task to executor
        try:
            future = self._executor.submit(self._execute_prefetch, tensor, name)
            with self._lock:
                self._in_flight[name] = future
            return True
        except Exception as e:
            with self._lock:
                self._active_keys.discard(name)
                self._stats["failed"] += 1
            logger.error("Failed to submit prefetch for %s: %s", name, e)
            return False

    def prefetch_many(self, tensors: Sequence[str | TensorRecord]) -> int:
        """Submit multiple tensors for prefetch in sequence.

        Returns the number of tensors successfully submitted.
        """
        submitted_count = 0
        for t in tensors:
            if self.prefetch(t):
                submitted_count += 1
        return submitted_count

    def _execute_prefetch(self, tensor: str | TensorRecord, name: str) -> bytes:
        try:
            # Execute read via underlying store
            data = self.store.read_sync(tensor)

            # Store into RAM cache
            self.cache.put(name, data)

            with self._lock:
                self._stats["completed"] += 1
                self._stats["bytes_prefetched"] += len(data)
                self._completed_unconsumed.add(name)

            if self._on_complete is not None:
                try:
                    self._on_complete(name, data)
                except Exception as cb_err:
                    logger.warning("Error in prefetch on_complete callback: %s", cb_err)

            return data
        except Exception as e:
            with self._lock:
                self._stats["failed"] += 1
            logger.error("Prefetch failed for tensor %s: %s", name, e)
            raise
        finally:
            with self._lock:
                self._active_keys.discard(name)
                self._in_flight.pop(name, None)

    def is_in_flight(self, tensor: str | TensorRecord) -> bool:
        """Check if a tensor is currently being prefetched."""
        name = self._get_tensor_name(tensor)
        with self._lock:
            return name in self._active_keys

    def mark_consumed(self, tensor: str | TensorRecord, waited: bool = False) -> None:
        """Record that a prefetched tensor was accessed by the consumer."""
        name = self._get_tensor_name(tensor)
        with self._lock:
            if name in self._completed_unconsumed:
                self._completed_unconsumed.discard(name)
                self._stats["consumed"] += 1
                if waited:
                    self._stats["waited"] += 1
                    self._stats["too_late"] += 1

    def wait_for(self, tensor: str | TensorRecord, timeout: float | None = None) -> bytes | None:
        """Wait for an in-flight prefetch of a tensor to complete."""
        name = self._get_tensor_name(tensor)
        with self._lock:
            future = self._in_flight.get(name)
        if future is not None:
            return future.result(timeout=timeout)
        # If not in-flight, return from cache if present
        return self.cache.get(name)

    def wait_all(self, timeout: float | None = None) -> None:
        """Wait for all currently in-flight prefetches to complete."""
        with self._lock:
            futures = list(self._in_flight.values())
        for f in futures:
            try:
                f.result(timeout=timeout)
            except Exception:
                pass

    def prefetch_for_node(
        self,
        current_node_or_step: str | int,
        dependency_planner: Any | None = None,
        lookahead: int | None = None,
        available_bytes: int | None = None,
    ) -> int:
        """Prefetch upcoming tensors determined by the dependency planner from the current node/step.

        Calculates upcoming candidates, filters out active in-flight and cached tensors,
        enforces cache budget headroom, and submits prefetch tasks.
        """
        planner = dependency_planner or getattr(self, "dependency_planner", None)
        if planner is None:
            raise ValueError("No TensorDependencyPlanner provided or configured on PrefetchEngine")

        with self._lock:
            active = set(self._active_keys)

        candidates = planner.get_prefetch_candidates(
            current_step=current_node_or_step,
            lookahead=lookahead,
            cache=self.cache,
            exclude_tensors=active,
            available_bytes=available_bytes,
        )

        return self.prefetch_many(candidates)

    def stats(self) -> dict[str, int]:
        """Return a copy of prefetch engine statistics with unused count."""
        with self._lock:
            s = dict(self._stats)
            s["in_flight"] = len(self._active_keys)
            s["unused"] = len(self._completed_unconsumed)
            return s

    def shutdown(self, wait: bool = True) -> None:
        """Gracefully shut down the prefetch engine."""
        with self._lock:
            if self._is_closed:
                return
            self._is_closed = True

        self._executor.shutdown(wait=wait)

    def close(self) -> None:
        self.shutdown(wait=True)

    def __enter__(self) -> PrefetchEngine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
