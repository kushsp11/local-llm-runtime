"""MoE Expert Cache & Demand-Paged Streaming Scheduler (Milestone M20).

Manages:
- Fine-grained caching and eviction of individual expert slices
- Memory-bounded resident expert budget
- Dynamic hit/miss accounting and bandwidth reduction telemetry
- Support for quantized and dense expert buffers
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import threading
import time
from typing import Any, Callable

from llmrt.models.moe import ExpertSlice, MoEConfig
from llmrt.models.quantization import QuantizedWeight, quantize_array

logger = logging.getLogger(__name__)


@dataclass
class MoECacheStats:
    total_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    bytes_streamed: int = 0
    bandwidth_saved_bytes: int = 0
    evictions: int = 0

    @property
    def hit_rate(self) -> float:
        return self.cache_hits / float(self.total_requests) if self.total_requests > 0 else 0.0

    @property
    def bus_reduction_pct(self) -> float:
        total_possible = self.bytes_streamed + self.bandwidth_saved_bytes
        return (self.bandwidth_saved_bytes / float(total_possible) * 100.0) if total_possible > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate_pct": round(self.hit_rate * 100.0, 2),
            "bytes_streamed_mb": round(self.bytes_streamed / (1024**2), 2),
            "bandwidth_saved_mb": round(self.bandwidth_saved_bytes / (1024**2), 2),
            "bus_reduction_pct": round(self.bus_reduction_pct, 2),
            "evictions": self.evictions,
        }


class MoEExpertCache:
    """Specialized LRU memory manager for fine-grained expert slices."""

    def __init__(
        self,
        capacity_bytes: int,
        config: MoEConfig,
        loader_fn: Callable[[int, int], ExpertSlice],  # (layer_idx, expert_idx) -> ExpertSlice
        quantize_experts: bool = False,
        quant_bits: int = 4,
        quant_group_size: int = 64,
    ) -> None:
        self.capacity_bytes = capacity_bytes
        self.config = config
        self.loader_fn = loader_fn
        self.quantize_experts = quantize_experts
        self.quant_bits = quant_bits
        self.quant_group_size = quant_group_size

        self._lock = threading.RLock()
        # Key: (layer_idx, expert_idx) -> ExpertSlice
        self._resident: dict[tuple[int, int], ExpertSlice] = {}
        self._last_used: dict[tuple[int, int], float] = {}
        self._pinned: set[tuple[int, int]] = set()
        self._used_bytes: int = 0

        self.stats = MoECacheStats()

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    def clear(self) -> None:
        """Evict all cached expert slices and reset memory usage."""
        with self._lock:
            self._resident.clear()
            self._last_used.clear()
            self._pinned.clear()
            self._used_bytes = 0

    def get_expert(self, layer_idx: int, expert_idx: int) -> ExpertSlice:
        """Fetch expert slice into device cache, evicting cold experts if budget is exceeded."""
        key = (layer_idx, expert_idx)
        now = time.monotonic()

        with self._lock:
            self.stats.total_requests += 1

            # 1. Cache Hit
            if key in self._resident:
                self.stats.cache_hits += 1
                self._last_used[key] = now
                return self._resident[key]

            # 2. Cache Miss: load from host / storage
            self.stats.cache_misses += 1
            expert = self.loader_fn(layer_idx, expert_idx)

            # Optional INT4 quantization on load
            if self.quantize_experts and not expert.is_quantized:
                expert.gate_proj = quantize_array(expert.gate_proj, group_size=self.quant_group_size, bits=self.quant_bits)
                expert.up_proj = quantize_array(expert.up_proj, group_size=self.quant_group_size, bits=self.quant_bits)
                expert.down_proj = quantize_array(expert.down_proj, group_size=self.quant_group_size, bits=self.quant_bits)
                expert.is_quantized = True
                expert.nbytes = expert.gate_proj.nbytes + expert.up_proj.nbytes + expert.down_proj.nbytes

            expert_bytes = expert.nbytes

            # Evict LRU unpinned experts until sufficient capacity exists
            while self._used_bytes + expert_bytes > self.capacity_bytes:
                evicted = self._evict_one_lru()
                if not evicted:
                    # All resident experts are pinned or capacity cannot fit one expert
                    break

            self._resident[key] = expert
            self._last_used[key] = now
            self._used_bytes += expert_bytes
            self.stats.bytes_streamed += expert_bytes

            # Account for savings from unselected experts
            single_expert_size = expert_bytes
            skipped_per_token = self.config.num_experts - self.config.top_k
            self.stats.bandwidth_saved_bytes += (skipped_per_token * single_expert_size) // self.config.top_k

            return expert

    def pin_expert(self, layer_idx: int, expert_idx: int) -> None:
        """Pin expert so it cannot be evicted during token forward compute."""
        with self._lock:
            self._pinned.add((layer_idx, expert_idx))

    def unpin_expert(self, layer_idx: int, expert_idx: int) -> None:
        """Unpin expert after token forward compute completes."""
        with self._lock:
            self._pinned.discard((layer_idx, expert_idx))

    def _evict_one_lru(self) -> bool:
        """Evict the single least recently used unpinned expert. Returns True if an expert was evicted."""
        candidates = [k for k in self._resident if k not in self._pinned]
        if not candidates:
            return False

        oldest_key = min(candidates, key=lambda k: self._last_used.get(k, 0.0))
        evicted_slice = self._resident.pop(oldest_key)
        self._last_used.pop(oldest_key, None)
        self._used_bytes -= evicted_slice.nbytes
        self.stats.evictions += 1
        return True

    def clear(self) -> None:
        with self._lock:
            self._resident.clear()
            self._last_used.clear()
            self._pinned.clear()
            self._used_bytes = 0
