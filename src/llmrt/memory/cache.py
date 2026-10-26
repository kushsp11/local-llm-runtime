from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock


@dataclass
class CacheEntry:
    key: str
    value: bytes
    size: int


class ByteLRUCache:
    """Simple byte-budgeted cache; correctness first, policy later."""

    def __init__(self, capacity_bytes: int):
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be > 0")
        self.capacity_bytes = capacity_bytes
        self._items: OrderedDict[str, CacheEntry] = OrderedDict()
        self._used = 0
        self._lock = Lock()

    @property
    def used_bytes(self) -> int:
        return self._used

    def get(self, key: str) -> bytes | None:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            self._items.move_to_end(key)
            return entry.value

    def put(self, key: str, value: bytes) -> None:
        size = len(value)
        if size > self.capacity_bytes:
            raise ValueError(f"Entry {key} ({size} bytes) exceeds cache capacity")

        with self._lock:
            old = self._items.pop(key, None)
            if old:
                self._used -= old.size

            while self._used + size > self.capacity_bytes and self._items:
                _, evicted = self._items.popitem(last=False)
                self._used -= evicted.size

            self._items[key] = CacheEntry(key, value, size)
            self._used += size

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._items.keys())
