from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import logging
from threading import Lock
import time
from typing import Any, Callable

from llmrt.device.buffer import DeviceBackend, DeviceBuffer, DeviceMemoryError, SimulatedDeviceBackend
from llmrt.device.cache import DeviceCache

logger = logging.getLogger(__name__)


@dataclass
class TransferStats:
    total_transfers: int = 0
    demand_transfers: int = 0
    prefetch_transfers: int = 0
    duplicate_requests: int = 0
    transferred_bytes: int = 0
    demand_transferred_bytes: int = 0
    prefetch_transferred_bytes: int = 0
    failed_transfers: int = 0
    transfer_latency_total_s: float = 0.0
    useful_prefetches: int = 0

    @property
    def unused_prefetches(self) -> int:
        return max(0, self.prefetch_transfers - self.useful_prefetches)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_transfers": self.total_transfers,
            "demand_transfers": self.demand_transfers,
            "prefetch_transfers": self.prefetch_transfers,
            "duplicate_requests": self.duplicate_requests,
            "transferred_bytes": self.transferred_bytes,
            "demand_transferred_bytes": self.demand_transferred_bytes,
            "prefetch_transferred_bytes": self.prefetch_transferred_bytes,
            "failed_transfers": self.failed_transfers,
            "transfer_latency_total_s": self.transfer_latency_total_s,
            "useful_prefetches": self.useful_prefetches,
            "unused_prefetches": self.unused_prefetches,
        }


class DeviceMemoryManager:
    """Coordinates host RAM to device memory transfers, device residency, and caching.

    Enforces:
    - Hard device budget: peak device memory <= capacity_bytes
    - Deduplication: simultaneous requests for the same in-flight tensor share one transfer Future
    - Failure recovery: transfer errors do not leave orphaned allocations or corrupt accounting
    - Separation: distinguishes demand transfers vs prefetch transfers
    """

    def __init__(
        self,
        capacity_bytes: int,
        backend: DeviceBackend | None = None,
        max_transfer_workers: int = 2,
    ):
        self.capacity_bytes = capacity_bytes
        self.backend = backend or SimulatedDeviceBackend()
        self.cache = DeviceCache(capacity_bytes)

        self._executor = ThreadPoolExecutor(
            max_workers=max_transfer_workers, thread_name_prefix="DeviceTransferWorker"
        )
        self._lock = Lock()
        self._in_flight: dict[str, Future[DeviceBuffer]] = {}
        self._prefetched_keys: set[str] = set()

        self._stats = TransferStats()
        self._is_closed = False

    def is_resident(self, tensor_name: str) -> bool:
        """Check if tensor is currently resident in device memory."""
        return self.cache.contains(tensor_name)

    def is_in_flight(self, tensor_name: str) -> bool:
        """Check if a transfer for this tensor is currently in progress."""
        with self._lock:
            return tensor_name in self._in_flight

    def get_buffer(self, tensor_name: str, host_data_supplier: Callable[[], bytes] | None = None) -> DeviceBuffer:
        """Retrieve a resident device buffer.

        If already resident, returns immediately.
        If a transfer is in-flight, waits for completion.
        If missing, performs a synchronous demand transfer using `host_data_supplier`.
        """
        do_demand = False
        with self._lock:
            # 1. Check if already resident
            buf = self.cache.get(tensor_name, touch=True)
            if buf is not None:
                if tensor_name in self._prefetched_keys:
                    self._stats.useful_prefetches += 1
                    self._prefetched_keys.remove(tensor_name)
                return buf

            # 2. Check if currently in-flight
            if tensor_name in self._in_flight:
                future = self._in_flight[tensor_name]
                if tensor_name in self._prefetched_keys:
                    self._stats.useful_prefetches += 1
                    self._prefetched_keys.remove(tensor_name)
            else:
                if host_data_supplier is None:
                    raise KeyError(f"Tensor '{tensor_name}' not resident in device memory and no host_data_supplier provided")
                # Register future to block subsequent concurrent requests
                future = Future()
                self._in_flight[tensor_name] = future
                # We will perform demand transfer synchronously for this caller
                do_demand = True

        if not do_demand:
            return future.result()

        try:
            host_data = host_data_supplier()
            buf = self._execute_transfer(tensor_name, host_data, is_prefetch=False)
            future.set_result(buf)
            return buf
        except Exception as e:
            with self._lock:
                self._in_flight.pop(tensor_name, None)
            future.set_exception(e)
            raise

    def stage_async(
        self,
        tensor_name: str,
        host_data_supplier: Callable[[], bytes],
        is_prefetch: bool = True,
    ) -> Future[DeviceBuffer] | None:
        """Submit an asynchronous host -> device transfer.

        Returns:
            Future[DeviceBuffer] if submitted or currently in-flight.
            None if already resident in device memory or closed.
        """
        with self._lock:
            if self._is_closed:
                return None

            # If already resident, skip
            if self.cache.contains(tensor_name):
                return None

            # Deduplication: If already in-flight, return existing future
            if tensor_name in self._in_flight:
                self._stats.duplicate_requests += 1
                return self._in_flight[tensor_name]

            future: Future[DeviceBuffer] = Future()
            self._in_flight[tensor_name] = future
            if is_prefetch:
                self._prefetched_keys.add(tensor_name)

        # Run transfer in thread pool
        self._executor.submit(
            self._async_transfer_task, tensor_name, host_data_supplier, future, is_prefetch
        )
        return future

    def _async_transfer_task(
        self,
        tensor_name: str,
        host_data_supplier: Callable[[], bytes],
        future: Future[DeviceBuffer],
        is_prefetch: bool,
    ) -> None:
        try:
            host_data = host_data_supplier()
            buf = self._execute_transfer(tensor_name, host_data, is_prefetch=is_prefetch)
            future.set_result(buf)
        except Exception as e:
            with self._lock:
                self._in_flight.pop(tensor_name, None)
            future.set_exception(e)

    def _execute_transfer(self, tensor_name: str, host_data: bytes, is_prefetch: bool) -> DeviceBuffer:
        t0 = time.perf_counter()
        try:
            # 1. Device backend transfer
            dev_buf = self.backend.transfer_to_device(tensor_name, host_data)

            # 2. Place in device cache (enforces hard capacity, evicting if needed)
            self.cache.put(dev_buf)

            elapsed = time.perf_counter() - t0
            with self._lock:
                self._stats.total_transfers += 1
                if is_prefetch:
                    self._stats.prefetch_transfers += 1
                    self._stats.prefetch_transferred_bytes += len(host_data)
                    self._prefetched_keys.add(tensor_name)
                else:
                    self._stats.demand_transfers += 1
                    self._stats.demand_transferred_bytes += len(host_data)
                self._stats.transferred_bytes += len(host_data)
                self._stats.transfer_latency_total_s += elapsed
                self._in_flight.pop(tensor_name, None)

            return dev_buf

        except Exception as e:
            with self._lock:
                self._stats.failed_transfers += 1
                self._in_flight.pop(tensor_name, None)
            logger.error("Failed to transfer tensor '%s' to device: %s", tensor_name, e)
            raise

    def wait_for(self, tensor_name: str, timeout: float | None = None) -> DeviceBuffer | None:
        """Wait for in-flight transfer of tensor_name."""
        future = None
        with self._lock:
            future = self._in_flight.get(tensor_name)
        if future is not None:
            return future.result(timeout=timeout)
        return self.cache.get(tensor_name)

    def wait_all(self, timeout: float | None = None) -> None:
        """Wait for all currently in-flight device transfers."""
        futures = []
        with self._lock:
            futures = list(self._in_flight.values())
        for f in futures:
            try:
                f.result(timeout=timeout)
            except Exception:
                pass

    def pin_buffer(self, tensor_name: str) -> bool:
        return self.cache.pin(tensor_name)

    def unpin_buffer(self, tensor_name: str) -> bool:
        return self.cache.unpin(tensor_name)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            t_stats = self._stats.to_dict()
            in_flight_count = len(self._in_flight)
        c_stats = self.cache.stats().to_dict()
        return {
            "cache": c_stats,
            "transfers": t_stats,
            "in_flight": in_flight_count,
        }

    def close(self) -> None:
        with self._lock:
            if self._is_closed:
                return
            self._is_closed = True
        self._executor.shutdown(wait=True)

    def shutdown(self) -> None:
        """Alias for close()."""
        self.close()

    def __enter__(self) -> DeviceMemoryManager:
        return self

    def __exit__(self, *args) -> None:
        self.close()
