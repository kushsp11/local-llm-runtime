from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import logging
from threading import Lock
import time
from typing import Any

from llmrt.device.buffer import DeviceBuffer, DeviceMemoryError

logger = logging.getLogger(__name__)


@dataclass
class DeviceMemoryStats:
    capacity_bytes: int
    used_bytes: int
    available_bytes: int
    resident_tensors: int
    allocations: int
    evictions: int
    hits: int
    misses: int
    eviction_failures: int
    peak_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "used_bytes": self.used_bytes,
            "available_bytes": self.available_bytes,
            "resident_tensors": self.resident_tensors,
            "allocations": self.allocations,
            "evictions": self.evictions,
            "hits": self.hits,
            "misses": self.misses,
            "eviction_failures": self.eviction_failures,
            "peak_bytes": self.peak_bytes,
        }


class DeviceCache:
    """Byte-budgeted LRU cache for the device memory tier.

    Enforces the hard invariant:
        used_bytes <= capacity_bytes
    at all times.

    Supports:
    - LRU eviction of unpinned and non-in-flight tensors
    - Pinned buffer protection (buffers marked pinned or executing cannot be evicted)
    - Rejection if buffer size exceeds total capacity or no evictable candidates exist
    """

    def __init__(self, capacity_bytes: int):
        if capacity_bytes <= 0:
            raise ValueError(f"capacity_bytes must be > 0, got {capacity_bytes}")
        self.capacity_bytes = capacity_bytes
        self._buffers: OrderedDict[str, DeviceBuffer] = OrderedDict()
        self._used = 0
        self._peak_bytes = 0
        self._lock = Lock()

        # Telemetry
        self._allocations = 0
        self._evictions = 0
        self._hits = 0
        self._misses = 0
        self._eviction_failures = 0

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used

    @property
    def available_bytes(self) -> int:
        with self._lock:
            return self.capacity_bytes - self._used

    def contains(self, tensor_name: str) -> bool:
        """Check if tensor is resident in device cache."""
        with self._lock:
            buf = self._buffers.get(tensor_name)
            return buf is not None and buf.is_resident

    def get(self, tensor_name: str, touch: bool = True) -> DeviceBuffer | None:
        """Retrieve device buffer by name. Updates LRU order if touch=True."""
        with self._lock:
            buf = self._buffers.get(tensor_name)
            if buf is None or not buf.is_resident:
                self._misses += 1
                return None

            self._hits += 1
            if touch:
                buf.touch()
                self._buffers.move_to_end(tensor_name)
            return buf

    def pin(self, tensor_name: str) -> bool:
        """Pin a buffer so it cannot be evicted."""
        with self._lock:
            buf = self._buffers.get(tensor_name)
            if buf is not None:
                buf.is_pinned = True
                return True
            return False

    def unpin(self, tensor_name: str) -> bool:
        """Unpin a buffer so it becomes eligible for eviction."""
        with self._lock:
            buf = self._buffers.get(tensor_name)
            if buf is not None:
                buf.is_pinned = False
                return True
            return False

    def put(self, buffer: DeviceBuffer) -> None:
        """Insert or replace buffer in device cache, evicting LRU candidates if necessary.

        Raises:
            DeviceMemoryError if buffer size exceeds capacity or no eligible eviction candidates exist.
        """
        size = buffer.size_bytes
        if size > self.capacity_bytes:
            raise DeviceMemoryError(
                f"Buffer for '{buffer.tensor_name}' ({size} bytes) exceeds total device capacity ({self.capacity_bytes} bytes)"
            )

        with self._lock:
            name = buffer.tensor_name

            # If replacing an existing buffer for this tensor, release its bytes first
            existing = self._buffers.pop(name, None)
            if existing is not None:
                self._used -= existing.size_bytes

            # Evict until there is room for size
            while self._used + size > self.capacity_bytes:
                # Find oldest unpinned, non-in-flight buffer
                candidate_key = None
                for k, b in self._buffers.items():
                    if not b.is_pinned and not b.is_in_flight:
                        candidate_key = k
                        break

                if candidate_key is None:
                    # Restore existing if there was one
                    if existing is not None:
                        self._buffers[name] = existing
                        self._used += existing.size_bytes
                    self._eviction_failures += 1
                    raise DeviceMemoryError(
                        f"Device out of memory: needed {size} bytes, used {self._used}/{self.capacity_bytes} bytes, "
                        f"but no eligible (unpinned, non-in-flight) tensors could be evicted."
                    )

                evicted = self._buffers.pop(candidate_key)
                evicted.is_resident = False
                self._used -= evicted.size_bytes
                self._evictions += 1
                logger.debug("Evicted tensor '%s' (%d bytes) from device cache", candidate_key, evicted.size_bytes)

            buffer.is_resident = True
            buffer.touch()
            self._buffers[name] = buffer
            self._used += size
            if self._used > self._peak_bytes:
                self._peak_bytes = self._used
            self._allocations += 1

    def remove(self, tensor_name: str) -> DeviceBuffer | None:
        """Explicitly remove a buffer from device cache."""
        with self._lock:
            buf = self._buffers.pop(tensor_name, None)
            if buf is not None:
                buf.is_resident = False
                self._used -= buf.size_bytes
                return buf
            return None

    def clear(self) -> None:
        """Clear all buffers from device cache."""
        with self._lock:
            for b in self._buffers.values():
                b.is_resident = False
            self._buffers.clear()
            self._used = 0

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._buffers.keys())

    def stats(self) -> DeviceMemoryStats:
        with self._lock:
            return DeviceMemoryStats(
                capacity_bytes=self.capacity_bytes,
                used_bytes=self._used,
                available_bytes=self.capacity_bytes - self._used,
                resident_tensors=len(self._buffers),
                allocations=self._allocations,
                evictions=self._evictions,
                hits=self._hits,
                misses=self._misses,
                eviction_failures=self._eviction_failures,
                peak_bytes=self._peak_bytes,
            )
