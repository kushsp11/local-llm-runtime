"""Prompt Prefix Cache for KV Cache Reuse across Multi-Turn Agent Loops.

Provides:
- PromptPrefixCache: Thread-safe prefix cache manager supporting:
  1. Fast-path in-place active sequence matching and truncation.
  2. Multi-session and branching sequence store with LRU eviction.
  3. Memory budgeting via max_cached_tokens and kv_budget_bytes.
  4. Snapshot capture and restoration for cross-session prefix reuse.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import logging
import threading
import time
from typing import Any, Sequence

logger = logging.getLogger(__name__)


def common_prefix_length(seq_a: Sequence[int], seq_b: Sequence[int]) -> int:
    """Compute the number of common leading tokens between two sequences."""
    limit = min(len(seq_a), len(seq_b))
    p = 0
    while p < limit and seq_a[p] == seq_b[p]:
        p += 1
    return p


@dataclass
class PrefixCacheEntry:
    """Metadata and optional tensor snapshots for a cached token sequence."""
    token_ids: tuple[int, ...]
    kv_snapshots: list[tuple[Any, Any]] | None = None  # Per-layer (k, v) snapshots
    last_access_time: float = field(default_factory=time.monotonic)
    hit_count: int = 0
    size_bytes: int = 0

    @property
    def token_count(self) -> int:
        return len(self.token_ids)

    def touch(self) -> None:
        self.last_access_time = time.monotonic()
        self.hit_count += 1


class PromptPrefixCache:
    """Thread-safe prefix cache manager for multi-turn conversational agents.

    Parameters
    ----------
    max_tokens : int
        Maximum number of total tokens retained across cached multi-session entries.
    min_reuse_tokens : int
        Minimum length of matching prefix required to trigger prefix reuse.
    kv_budget_bytes : int | None
        Optional maximum memory budget in bytes for stored tensor snapshots.
    """

    def __init__(
        self,
        max_tokens: int = 16384,
        min_reuse_tokens: int = 16,
        kv_budget_bytes: int | None = None,
    ) -> None:
        self.max_tokens = max_tokens
        self.min_reuse_tokens = min_reuse_tokens
        self.kv_budget_bytes = kv_budget_bytes

        self._lock = threading.RLock()

        # Fast-path active sequence (currently loaded in decoder KV caches)
        self.active_prefix_tokens: tuple[int, ...] = ()

        # Multi-session / branching store: token_ids -> PrefixCacheEntry (LRU ordered)
        self._entries: OrderedDict[tuple[int, ...], PrefixCacheEntry] = OrderedDict()
        self._total_cached_tokens: int = 0
        self._total_cached_bytes: int = 0

        # Telemetry
        self.total_hits: int = 0
        self.total_misses: int = 0
        self.total_reused_tokens: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def match_prefix(self, prompt_token_ids: Sequence[int]) -> int:
        """Find the longest matching prefix length for the given prompt tokens.

        First checks the active sequence (fast path: 0-overhead in-place truncation).
        Also checks stored multi-session entries to support branching conversations.

        Returns
        -------
        int
            Length of the longest matching prefix P.
        """
        with self._lock:
            prompt_tuple = tuple(prompt_token_ids)
            if not prompt_tuple:
                return 0

            # 1. Fast path: check against active sequence
            p_active = common_prefix_length(prompt_tuple, self.active_prefix_tokens)

            # 2. Check stored multi-session / branching entries
            p_best_entry = 0
            best_entry_key: tuple[int, ...] | None = None

            for key, entry in self._entries.items():
                p = common_prefix_length(prompt_tuple, key)
                if p > p_best_entry:
                    p_best_entry = p
                    best_entry_key = key

            # Touch LRU for hit entry if it beats or matches active
            if best_entry_key is not None and p_best_entry >= self.min_reuse_tokens:
                entry = self._entries[best_entry_key]
                entry.touch()
                self._entries.move_to_end(best_entry_key)

            p_max = max(p_active, p_best_entry)

            if p_max >= self.min_reuse_tokens:
                self.total_hits += 1
                self.total_reused_tokens += p_max
            else:
                self.total_misses += 1

            return p_max

    def has_active_match(
        self,
        prompt_token_ids: Sequence[int],
        length: int,
        decoder: Any | None = None,
    ) -> bool:
        """Check whether the active decoder cache contains the specified prefix."""
        with self._lock:
            if length <= 0 or length > len(self.active_prefix_tokens) or length > len(prompt_token_ids):
                return False
            if decoder is not None and hasattr(decoder, "step_count") and length > decoder.step_count:
                return False
            return self.active_prefix_tokens[:length] == tuple(prompt_token_ids[:length])

    def update(
        self,
        prompt_ids: Sequence[int],
        generated_ids: Sequence[int] = (),
        kv_snapshots: list[tuple[Any, Any]] | None = None,
    ) -> None:
        """Register a completed prompt + generation sequence in the cache.

        Parameters
        ----------
        prompt_ids : Sequence[int]
            The input prompt token IDs.
        generated_ids : Sequence[int]
            Any generated token IDs produced during the turn.
        kv_snapshots : list[tuple[Any, Any]] | None
            Optional list of per-layer (K, V) tensors to enable cross-session reuse.
        """
        with self._lock:
            full_seq = tuple(prompt_ids) + tuple(generated_ids)
            if not full_seq:
                return

            # Set as active sequence
            self.active_prefix_tokens = full_seq

            # Estimate snapshot byte size if provided
            size_bytes = 0
            if kv_snapshots:
                for k_arr, v_arr in kv_snapshots:
                    if hasattr(k_arr, "nbytes"):
                        size_bytes += int(k_arr.nbytes + v_arr.nbytes)

            # Store in LRU cache
            if full_seq in self._entries:
                old_entry = self._entries.pop(full_seq)
                self._total_cached_tokens -= old_entry.token_count
                self._total_cached_bytes -= old_entry.size_bytes

            entry = PrefixCacheEntry(
                token_ids=full_seq,
                kv_snapshots=kv_snapshots,
                last_access_time=time.monotonic(),
                size_bytes=size_bytes,
            )
            self._entries[full_seq] = entry
            self._total_cached_tokens += entry.token_count
            self._total_cached_bytes += size_bytes

            self._enforce_budget()

    def restore_decoder_state(
        self,
        decoder: Any,
        target_len: int,
        prompt_token_ids: Sequence[int],
    ) -> bool:
        """Ensure decoder holds the valid KV states up to target_len.

        If the active decoder sequence matches prompt_token_ids[:target_len],
        simply truncates the decoder in-place (0 ms overhead).
        Otherwise, finds a matching cached snapshot and restores it into the decoder.

        Returns
        -------
        bool
            True if decoder was successfully prepared to target_len, False if full prefill is needed.
        """
        with self._lock:
            prompt_prefix = tuple(prompt_token_ids[:target_len])

            # Case A: Active decoder matches in-place
            if self.has_active_match(prompt_token_ids, target_len, decoder=decoder):
                try:
                    decoder.truncate(target_len)
                    self.active_prefix_tokens = prompt_prefix
                    return True
                except Exception as err:
                    logger.debug("Failed in-place truncation: %s", err)

            # Case B: Cross-session match from stored snapshots
            for key, entry in reversed(self._entries.items()):
                p = common_prefix_length(prompt_prefix, key)
                if p >= target_len and entry.kv_snapshots:
                    # Restore per-layer tensors
                    try:
                        import mlx.core as mx
                        if any(
                            k_snap.shape[1] < target_len or v_snap.shape[1] < target_len
                            for k_snap, v_snap in entry.kv_snapshots
                            if hasattr(k_snap, "shape") and len(k_snap.shape) > 1
                        ):
                            continue
                        for dec, (k_snap, v_snap) in zip(decoder._decoders, entry.kv_snapshots):
                            if hasattr(dec, "kv_cache") and dec.kv_cache is not None:
                                dec.kv_cache._k = k_snap[:, :target_len, :]
                                dec.kv_cache._v = v_snap[:, :target_len, :]
                                mx.eval(dec.kv_cache._k, dec.kv_cache._v)
                                dec.kv_cache._seq_len = target_len
                                dec.step_count = target_len
                        decoder.step_count = target_len
                        self.active_prefix_tokens = prompt_prefix
                        entry.touch()
                        return True
                    except Exception as err:
                        logger.debug("Failed to restore KV snapshot: %s", err)

            return False

    def clear(self) -> None:
        """Clear all active and cached prefix entries."""
        with self._lock:
            self.active_prefix_tokens = ()
            self._entries.clear()
            self._total_cached_tokens = 0
            self._total_cached_bytes = 0

    def get_stats(self) -> dict[str, Any]:
        """Return operational telemetry for prefix caching."""
        with self._lock:
            return {
                "active_prefix_tokens": len(self.active_prefix_tokens),
                "cached_entries": len(self._entries),
                "total_cached_tokens": self._total_cached_tokens,
                "total_cached_bytes": self._total_cached_bytes,
                "total_hits": self.total_hits,
                "total_misses": self.total_misses,
                "total_reused_tokens": self.total_reused_tokens,
            }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _enforce_budget(self) -> None:
        """Evict oldest entries when exceeding max_tokens or kv_budget_bytes."""
        while self._entries and (
            self._total_cached_tokens > self.max_tokens
            or (self.kv_budget_bytes is not None and self._total_cached_bytes > self.kv_budget_bytes)
        ):
            # Don't evict the single active sequence if it's the only one
            if len(self._entries) == 1 and next(iter(self._entries)) == self.active_prefix_tokens:
                break
            oldest_key, oldest_entry = self._entries.popitem(last=False)
            self._total_cached_tokens -= oldest_entry.token_count
            self._total_cached_bytes -= oldest_entry.size_bytes


__all__ = ["PromptPrefixCache", "PrefixCacheEntry", "common_prefix_length"]
