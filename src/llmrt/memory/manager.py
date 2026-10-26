from pathlib import Path

from llmrt.memory.cache import ByteLRUCache
from llmrt.storage.manifest import TensorRecord
from llmrt.storage.tensor_store import TensorStore


class MemoryManager:
    """Moves tensor bytes between SSD-backed storage and RAM cache."""

    def __init__(self, store: TensorStore, ram_budget_bytes: int):
        self.store = store
        self.ram = ByteLRUCache(ram_budget_bytes)
        self.stats = {"cache_hits": 0, "cache_misses": 0, "ssd_reads": 0, "bytes_read": 0}

    def get(self, tensor: TensorRecord) -> bytes:
        cached = self.ram.get(tensor.name)
        if cached is not None:
            self.stats["cache_hits"] += 1
            return cached

        self.stats["cache_misses"] += 1
        data = self.store.read(tensor)
        self.stats["ssd_reads"] += 1
        self.stats["bytes_read"] += len(data)
        self.ram.put(tensor.name, data)
        return data

    def prefetch(self, tensors: list[TensorRecord]) -> None:
        for tensor in tensors:
            if self.ram.get(tensor.name) is None:
                self.get(tensor)
