"""M4C & M8 — KV Cache for incremental autoregressive execution.

Stores per-layer key and value tensors accumulated across decode steps.
Supports:
1. Block-based structured storage with KVResidencyManager integration (M8).
2. Explicit KV memory tracking, device budget enforcement, and host RAM tiering.
3. Fallback compatibility with unmanaged direct concatenation (M4C/M5/M6).

Layout convention
-----------------
    K cache : [num_kv_heads, seq_so_far, head_dim]   (MLX array or CPU list)
    V cache : [num_kv_heads, seq_so_far, head_dim]   (MLX array or CPU list)

The cache always stores tensors in the *pre-RoPE* layout — i.e. keys are
stored before rotation.  RoPE is applied at attention time using the absolute
position index stored alongside each cached entry so that incremental
positions are consistent with full-sequence computation.

Thread-safety
-------------
KVCache is NOT thread-safe.  It is intended to be used from a single
autoregressive decode loop.  Concurrent access is the caller's responsibility.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from llmrt.execution.kv_manager import KVBlock, KVResidencyManager, KVResidencyState


class KVCacheError(RuntimeError):
    """Raised when the KV cache is in an inconsistent state."""
    pass


class KVCache:
    """Per-layer KV cache for incremental (one-token-at-a-time) decoding.

    Supports two storage modes:
    - Managed block mode (M8): backed by a KVResidencyManager for block-level paging,
      residency tracking, host spillover, and memory budgets.
    - Legacy unmanaged mode (M4C): simple concatenation of arrays in unified memory.

    Parameters
    ----------
    num_heads : int
        Number of attention heads.
    head_dim : int
        Dimension of each attention head.
    max_seq_len : int
        Hard upper bound on sequence length. Appending beyond this raises
        KVCacheError to enforce memory safety under constrained budgets.
    num_kv_heads : int | None
        Number of key/value heads (for GQA/MQA). Defaults to num_heads.
    layer_idx : int
        Decoder layer index (used by KVResidencyManager).
    residency_manager : KVResidencyManager | None
        Optional M8 manager for KV memory accounting and residency arbitration.
    block_size : int
        Token capacity per block in managed mode (default 16).
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        max_seq_len: int = 2048,
        num_kv_heads: int | None = None,
        layer_idx: int = 0,
        residency_manager: KVResidencyManager | None = None,
        block_size: int = 16,
        enable_attention_sink: bool = False,
        sink_tokens: int = 4,
        sliding_window_size: int | None = None,
        quantize_kv: bool = False,
        kv_quant_bits: int = 8,
        kv_quant_group_size: int = 32,
    ) -> None:
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.layer_idx = layer_idx
        self.residency_manager = residency_manager
        self.block_size = block_size
        self.enable_attention_sink = enable_attention_sink
        self.sink_tokens = sink_tokens
        self.sliding_window_size = sliding_window_size
        self.quantize_kv = quantize_kv
        self.kv_quant_bits = kv_quant_bits
        self.kv_quant_group_size = min(kv_quant_group_size, head_dim)
        self.total_tokens_seen: int = 0
        self.tokens_evicted: int = 0

        # Accumulated cache tensors. None until first append.
        self._k: Any = None  # [num_kv_heads, seq_so_far, head_dim]
        self._v: Any = None  # [num_kv_heads, seq_so_far, head_dim]
        self._seq_len: int = 0

        # Managed block storage: list of KVBlock objects
        self._blocks: list[KVBlock] = []

        from llmrt.execution.page_table import KVPageTable
        self.page_table = KVPageTable(
            layer_idx=self.layer_idx,
            allow_discontinuous=self.enable_attention_sink,
        )

        # Track which backend is in use
        self._using_mlx: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def seq_len(self) -> int:
        """Number of tokens whose K/V have been appended so far."""
        return self._seq_len

    @property
    def current_length(self) -> int:
        """Alias for seq_len."""
        return self._seq_len

    @property
    def blocks(self) -> list[KVBlock]:
        return self._blocks

    @property
    def resident_bytes(self) -> int:
        """Current bytes of K and V resident on device for this layer."""
        if self.residency_manager is not None:
            return sum(b.size_bytes for b in self._blocks if b.residency_state == KVResidencyState.DEVICE)
        if self._k is not None and hasattr(self._k, "nbytes"):
            return int(self._k.nbytes + self._v.nbytes)
        return 0

    def is_empty(self) -> bool:
        return self._seq_len == 0

    def append(self, k_new: Any, v_new: Any) -> None:
        """Append a new slice of K and V to the cache.

        Parameters
        ----------
        k_new : mx.array or list
            Shape [num_kv_heads, new_tokens, head_dim].
        v_new : mx.array or list
            Shape [num_kv_heads, new_tokens, head_dim].
        """
        try:
            import mlx.core as mx
            _is_mlx = isinstance(k_new, mx.array)
        except ImportError:
            _is_mlx = False

        if _is_mlx:
            self._append_mlx(k_new, v_new)
        else:
            self._append_cpu(k_new, v_new)

    def get(self) -> tuple[Any, Any]:
        """Return full accumulated (K, V) tensors ready for attention.

        In managed mode, verifies all layer blocks are resident on device
        (reloading from host memory if previously evicted under memory pressure)
        and concatenates block slices.

        Returns
        -------
        (k, v) : tuple
            Each is shape [num_kv_heads, seq_so_far, head_dim].
        """
        if self._seq_len == 0:
            raise KVCacheError("KVCache is empty — nothing to retrieve")

        if self.residency_manager is not None and self._blocks:
            # 1. Ensure all blocks for this layer are resident on device
            self.residency_manager.ensure_layer_resident(self.layer_idx)

            # 2. Gather device tensors from all blocks
            import mlx.core as mx
            from llmrt.models.quantization import QuantizedWeight, dequantize_weight
            k_parts = [
                (dequantize_weight(b.k_device) if isinstance(b.k_device, QuantizedWeight) else b.k_device)
                for b in self._blocks if b.k_device is not None
            ]
            v_parts = [
                (dequantize_weight(b.v_device) if isinstance(b.v_device, QuantizedWeight) else b.v_device)
                for b in self._blocks if b.v_device is not None
            ]
            if len(k_parts) == 1:
                return k_parts[0], v_parts[0]
            k_full = mx.concatenate(k_parts, axis=1)
            v_full = mx.concatenate(v_parts, axis=1)
            mx.eval(k_full)
            mx.eval(v_full)
            return k_full, v_full

        if self._k is not None:
            from llmrt.models.quantization import QuantizedWeight, dequantize_weight
            if isinstance(self._k, QuantizedWeight):
                k_dec = dequantize_weight(self._k)
                v_dec = dequantize_weight(self._v)
                return k_dec, v_dec

        return self._k, self._v

    def truncate(self, target_len: int) -> None:
        """Truncates the accumulated KV cache to target_len in-place.

        Parameters
        ----------
        target_len : int
            New sequence length. Must satisfy 0 <= target_len <= self._seq_len.
            If target_len == self._seq_len, this is a no-op.
            If target_len == 0, calls self.reset().

        Raises
        ------
        KVCacheError
            If target_len < 0 or target_len > self._seq_len.
        """
        if target_len < 0 or target_len > self._seq_len:
            raise KVCacheError(f"Invalid target_len {target_len} for seq_len {self._seq_len}")

        if target_len == self._seq_len:
            return

        if target_len == 0:
            self.reset()
            return

        if self.residency_manager is not None and self._blocks:
            kept_blocks: list[KVBlock] = []
            for b in self._blocks:
                if b.end_pos <= target_len:
                    kept_blocks.append(b)
                elif b.start_pos < target_len < b.end_pos:
                    keep_cnt = target_len - b.start_pos
                    old_bytes = b.size_bytes
                    prev_tokens = b.token_count
                    b.token_count = keep_cnt
                    if b.k_device is not None:
                        b.dequantize()
                        try:
                            import mlx.core as mx
                            if isinstance(b.k_device, mx.array):
                                b.k_device = b.k_device[:, :keep_cnt, :]
                                b.v_device = b.v_device[:, :keep_cnt, :]
                                mx.eval(b.k_device, b.v_device)
                                if self.quantize_kv:
                                    b.quantize(bits=self.kv_quant_bits, group_size=self.kv_quant_group_size)
                                if b.k_host is not None and b.k_host != b"cpu_list":
                                    b.k_host = bytes(memoryview(b.k_device))
                                    b.v_host = bytes(memoryview(b.v_device))
                            else:
                                b.k_device = [b.k_device[h][:keep_cnt] for h in range(b.num_kv_heads)]
                                b.v_device = [b.v_device[h][:keep_cnt] for h in range(b.num_kv_heads)]
                        except ImportError:
                            b.k_device = [b.k_device[h][:keep_cnt] for h in range(b.num_kv_heads)]
                            b.v_device = [b.v_device[h][:keep_cnt] for h in range(b.num_kv_heads)]
                    elif b.k_host is not None and b.k_host != b"cpu_list":
                        try:
                            import mlx.core as mx
                            dtype = mx.bfloat16 if "bfloat16" in b.dtype_str else (mx.float16 if "16" in b.dtype_str else mx.float32)
                            k_arr = mx.array(memoryview(b.k_host), dtype=mx.uint8).view(dtype).reshape(b.num_kv_heads, prev_tokens, b.head_dim)
                            v_arr = mx.array(memoryview(b.v_host), dtype=mx.uint8).view(dtype).reshape(b.num_kv_heads, prev_tokens, b.head_dim)
                            k_arr = k_arr[:, :keep_cnt, :]
                            v_arr = v_arr[:, :keep_cnt, :]
                            mx.eval(k_arr, v_arr)
                            b.k_host = bytes(memoryview(k_arr))
                            b.v_host = bytes(memoryview(v_arr))
                        except Exception:
                            pass
                    new_bytes = b.size_bytes
                    if b.residency_state == KVResidencyState.DEVICE:
                        with self.residency_manager._lock:
                            self.residency_manager.resident_bytes = max(
                                0, self.residency_manager.resident_bytes - (old_bytes - new_bytes)
                            )
                    kept_blocks.append(b)
                else:
                    self.page_table.unregister_page(b.block_id)
                    with self.residency_manager._lock:
                        self.residency_manager._blocks.pop(b.block_id, None)
                        if b.residency_state == KVResidencyState.DEVICE:
                            self.residency_manager.resident_bytes = max(
                                0, self.residency_manager.resident_bytes - b.size_bytes
                            )

            self._blocks = kept_blocks
            self._seq_len = sum(b.token_count for b in self._blocks)

        if self._k is not None:
            from llmrt.models.quantization import QuantizedWeight, dequantize_weight, quantize_array
            if isinstance(self._k, QuantizedWeight):
                k_dec = dequantize_weight(self._k)[:, :target_len, :]
                v_dec = dequantize_weight(self._v)[:, :target_len, :]
                import mlx.core as mx
                mx.eval(k_dec, v_dec)
                self._k = quantize_array(k_dec, group_size=self.kv_quant_group_size, bits=self.kv_quant_bits)
                self._v = quantize_array(v_dec, group_size=self.kv_quant_group_size, bits=self.kv_quant_bits)
            else:
                try:
                    import mlx.core as mx
                    if isinstance(self._k, mx.array):
                        self._k = self._k[:, :target_len, :]
                        self._v = self._v[:, :target_len, :]
                        mx.eval(self._k, self._v)
                    elif isinstance(self._k, list):
                        for h in range(self.num_kv_heads):
                            self._k[h] = self._k[h][:target_len]
                            self._v[h] = self._v[h][:target_len]
                except ImportError:
                    if isinstance(self._k, list):
                        for h in range(self.num_kv_heads):
                            self._k[h] = self._k[h][:target_len]
                            self._v[h] = self._v[h][:target_len]

            self._seq_len = target_len

    def reset(self) -> None:
        """Clear the cache for a new generation sequence."""
        self._k = None
        self._v = None
        self._seq_len = 0
        self.total_tokens_seen = 0
        self.tokens_evicted = 0
        self._using_mlx = False
        self._blocks.clear()
        self.page_table.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _append_mlx(self, k_new: Any, v_new: Any) -> None:
        import mlx.core as mx

        # Validate shape: [num_kv_heads, new_tokens, head_dim]
        if k_new.ndim != 3 or k_new.shape[0] != self.num_kv_heads or k_new.shape[2] != self.head_dim:
            raise KVCacheError(
                f"K shape mismatch: expected [num_kv_heads={self.num_kv_heads}, *, head_dim={self.head_dim}] "
                f"got {tuple(k_new.shape)}"
            )
        if v_new.ndim != 3 or v_new.shape[0] != self.num_kv_heads or v_new.shape[2] != self.head_dim:
            raise KVCacheError(
                f"V shape mismatch: expected [num_kv_heads={self.num_kv_heads}, *, head_dim={self.head_dim}] "
                f"got {tuple(v_new.shape)}"
            )

        new_tokens = k_new.shape[1]
        self.total_tokens_seen += new_tokens

        max_capacity = (
            (self.sink_tokens + self.sliding_window_size)
            if (self.enable_attention_sink and self.sliding_window_size is not None)
            else self.max_seq_len
        )

        if self._seq_len + new_tokens > max_capacity:
            if not self.enable_attention_sink:
                raise KVCacheError(
                    f"KV cache overflow: current={self._seq_len}, new={new_tokens}, "
                    f"max_seq_len={self.max_seq_len}"
                )
            # Evict from middle: preserve first sink_tokens, drop oldest from rolling window
            excess = (self._seq_len + new_tokens) - max_capacity
            self.tokens_evicted += excess
            if self._k is not None:
                from llmrt.models.quantization import QuantizedWeight, dequantize_weight
                k_dec = dequantize_weight(self._k) if isinstance(self._k, QuantizedWeight) else self._k
                v_dec = dequantize_weight(self._v) if isinstance(self._v, QuantizedWeight) else self._v
                keep_window = max_capacity - self.sink_tokens - new_tokens
                if keep_window > 0:
                    k_sink = k_dec[:, :self.sink_tokens, :]
                    v_sink = v_dec[:, :self.sink_tokens, :]
                    k_win = k_dec[:, -keep_window:, :]
                    v_win = v_dec[:, -keep_window:, :]
                    k_trimmed = mx.concatenate([k_sink, k_win], axis=1)
                    v_trimmed = mx.concatenate([v_sink, v_win], axis=1)
                else:
                    k_trimmed = k_dec[:, :self.sink_tokens, :]
                    v_trimmed = v_dec[:, :self.sink_tokens, :]
                if self.quantize_kv:
                    from llmrt.models.quantization import quantize_array
                    self._k = quantize_array(k_trimmed, group_size=self.kv_quant_group_size, bits=self.kv_quant_bits)
                    self._v = quantize_array(v_trimmed, group_size=self.kv_quant_group_size, bits=self.kv_quant_bits)
                else:
                    self._k = k_trimmed
                    self._v = v_trimmed
                self._seq_len = self._k.shape[1]

        if self.residency_manager is not None:
            # Managed mode: append into blocks
            self._append_mlx_managed(k_new, v_new)
            if self.enable_attention_sink and self.sliding_window_size is not None:
                max_capacity = self.sink_tokens + self.sliding_window_size
                while sum(b.token_count for b in self._blocks) > max_capacity:
                    victim_idx = next((i for i, b in enumerate(self._blocks) if not b.is_pinned), None)
                    if victim_idx is None:
                        break
                    victim = self._blocks.pop(victim_idx)
                    self.page_table.unregister_page(victim.block_id)
                    self.tokens_evicted += victim.token_count
            self._seq_len = sum(b.token_count for b in self._blocks)
        else:
            # Unmanaged mode: simple concat
            from llmrt.models.quantization import quantize_array, dequantize_weight, QuantizedWeight
            if self._k is None:
                if self.quantize_kv:
                    self._k = quantize_array(k_new, group_size=self.kv_quant_group_size, bits=self.kv_quant_bits)
                    self._v = quantize_array(v_new, group_size=self.kv_quant_group_size, bits=self.kv_quant_bits)
                else:
                    self._k = k_new
                    self._v = v_new
            else:
                if self.quantize_kv:
                    k_curr = dequantize_weight(self._k) if isinstance(self._k, QuantizedWeight) else self._k
                    v_curr = dequantize_weight(self._v) if isinstance(self._v, QuantizedWeight) else self._v
                    k_merged = mx.concatenate([k_curr, k_new], axis=1)
                    v_merged = mx.concatenate([v_curr, v_new], axis=1)
                    mx.eval(k_merged, v_merged)
                    self._k = quantize_array(k_merged, group_size=self.kv_quant_group_size, bits=self.kv_quant_bits)
                    self._v = quantize_array(v_merged, group_size=self.kv_quant_group_size, bits=self.kv_quant_bits)
                else:
                    self._k = mx.concatenate([self._k, k_new], axis=1)
                    self._v = mx.concatenate([self._v, v_new], axis=1)
                    mx.eval(self._k)
                    mx.eval(self._v)
            self._seq_len = self._k.shape[1]

        self._using_mlx = True

    def _append_mlx_managed(self, k_new: Any, v_new: Any) -> None:
        """Store into discrete KVBlock pages managed by KVResidencyManager."""
        import mlx.core as mx

        new_tokens = k_new.shape[1]
        dtype_str = "bfloat16" if k_new.dtype == mx.bfloat16 else ("float16" if k_new.dtype == mx.float16 else "float32")

        cur_offset = 0
        while cur_offset < new_tokens:
            # Get or create active block
            if not self._blocks or self._blocks[-1].is_full:
                block_idx = len(self._blocks)
                start_pos = self._blocks[-1].end_pos if self._blocks else 0
                assert self.residency_manager is not None
                block = self.residency_manager.create_block(
                    layer_idx=self.layer_idx,
                    block_idx=block_idx,
                    start_pos=start_pos,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    dtype_str=dtype_str,
                )
                if self.enable_attention_sink and start_pos < self.sink_tokens:
                    block.is_pinned = True
                self._blocks.append(block)
                self.page_table.register_page(block)

            block = self._blocks[-1]
            if block.residency_state != KVResidencyState.DEVICE:
                assert self.residency_manager is not None
                was_pinned = block.is_pinned
                block.is_pinned = True
                try:
                    self.residency_manager.enforce_budget(required_extra_bytes=block.size_bytes)
                finally:
                    block.is_pinned = was_pinned
                reloaded = block.reload_to_device()
                self.residency_manager.resident_bytes += reloaded
                self.residency_manager.reloaded_bytes += reloaded
                self.residency_manager.reload_events += 1

            space_left = block.block_size - block.token_count
            chunk_tokens = min(space_left, new_tokens - cur_offset)

            k_slice = k_new[:, cur_offset : cur_offset + chunk_tokens, :]
            v_slice = v_new[:, cur_offset : cur_offset + chunk_tokens, :]

            if block.token_count == 0 or block.k_device is None:
                block.k_device = k_slice
                block.v_device = v_slice
            else:
                block.dequantize()
                block.k_device = mx.concatenate([block.k_device, k_slice], axis=1)
                block.v_device = mx.concatenate([block.v_device, v_slice], axis=1)

            mx.eval(block.k_device, block.v_device)
            if hasattr(mx, "synchronize"):
                mx.synchronize()
            block.token_count += chunk_tokens
            block.touch()

            if self.quantize_kv and block.is_full:
                block.quantize(bits=self.kv_quant_bits, group_size=self.kv_quant_group_size)

            # Account memory in manager
            added_bytes = int(k_slice.nbytes + v_slice.nbytes)
            assert self.residency_manager is not None
            self.residency_manager.register_allocation(added_bytes)

            cur_offset += chunk_tokens

    def _append_cpu(self, k_new: list, v_new: list) -> None:
        """CPU fallback for testing. k_new/v_new are nested lists [H_kv, new_T, D]."""
        new_tokens = len(k_new[0]) if k_new else 0
        self.total_tokens_seen += new_tokens

        max_capacity = (
            (self.sink_tokens + self.sliding_window_size)
            if (self.enable_attention_sink and self.sliding_window_size is not None)
            else self.max_seq_len
        )

        if self._seq_len + new_tokens > max_capacity:
            if not self.enable_attention_sink:
                raise KVCacheError(
                    f"KV cache overflow: current={self._seq_len}, new={new_tokens}, "
                    f"max_seq_len={self.max_seq_len}"
                )
            excess = (self._seq_len + new_tokens) - max_capacity
            self.tokens_evicted += excess
            if self._k is not None:
                keep_window = max_capacity - self.sink_tokens - new_tokens
                for h in range(self.num_kv_heads):
                    sink_k = self._k[h][:self.sink_tokens]
                    sink_v = self._v[h][:self.sink_tokens]
                    win_k = self._k[h][-keep_window:] if keep_window > 0 else []
                    win_v = self._v[h][-keep_window:] if keep_window > 0 else []
                    self._k[h] = sink_k + win_k
                    self._v[h] = sink_v + win_v
                self._seq_len = len(self._k[0])

        if self._k is None:
            self._k = [[list(k_new[h][t]) for t in range(new_tokens)] for h in range(self.num_kv_heads)]
            self._v = [[list(v_new[h][t]) for t in range(new_tokens)] for h in range(self.num_kv_heads)]
        else:
            for h in range(self.num_kv_heads):
                for t in range(new_tokens):
                    self._k[h].append(list(k_new[h][t]))
                    self._v[h].append(list(v_new[h][t]))

        self._seq_len += new_tokens

    def __repr__(self) -> str:
        return (
            f"KVCache(layer_idx={self.layer_idx}, num_heads={self.num_heads}, "
            f"num_kv_heads={self.num_kv_heads}, head_dim={self.head_dim}, "
            f"seq_len={self._seq_len}, max_seq_len={self.max_seq_len}, "
            f"blocks={len(self._blocks)}, managed={self.residency_manager is not None})"
        )
