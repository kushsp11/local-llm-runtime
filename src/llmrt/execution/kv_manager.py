"""M8 — KV Memory Management & Residency.

Provides:
- KVBlock: A discrete page of Key and Value tensors for a specific layer and token range.
- KVResidencyManager: Coordinates KV block allocation, device residency, host staging,
  eviction under memory pressure, and demand reload.
- ManagedKVCache: Per-layer KV cache interface backed by KVResidencyManager.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
import math
import time
from typing import Any

logger = logging.getLogger(__name__)


class KVResidencyState(str, Enum):
    DEVICE = "device"
    HOST = "host"
    EVICTED = "evicted"


class KVMemoryError(RuntimeError):
    """Raised when KV memory allocation or residency management fails."""
    pass


@dataclass
class KVBlockMetadata:
    """Metadata tracking a single KV cache block."""
    block_id: str
    layer_idx: int
    block_idx: int
    start_pos: int
    end_pos: int  # exclusive
    num_kv_heads: int
    head_dim: int
    token_count: int
    size_bytes: int
    residency_state: KVResidencyState
    last_access_time: float
    is_pinned: bool = False
    dtype_str: str = "bfloat16"

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "layer_idx": self.layer_idx,
            "block_idx": self.block_idx,
            "start_pos": self.start_pos,
            "end_pos": self.end_pos,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "token_count": self.token_count,
            "size_bytes": self.size_bytes,
            "residency_state": self.residency_state.value,
            "last_access_time": self.last_access_time,
            "is_pinned": self.is_pinned,
            "dtype_str": self.dtype_str,
        }


class KVBlock:
    """A discrete block of Key and Value tensors spanning up to block_size tokens."""

    def __init__(
        self,
        block_id: str,
        layer_idx: int,
        block_idx: int,
        start_pos: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        dtype_str: str = "bfloat16",
    ) -> None:
        self.block_id = block_id
        self.layer_idx = layer_idx
        self.block_idx = block_idx
        self.start_pos = start_pos
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.dtype_str = dtype_str

        # Tokens currently held in this block (<= block_size)
        self.token_count: int = 0

        # Device tensors (MLX or CPU list)
        self.k_device: Any = None
        self.v_device: Any = None

        # Host serialized storage (when evicted from device)
        self.k_host: bytes | None = None
        self.v_host: bytes | None = None

        self.residency_state = KVResidencyState.DEVICE
        self.last_access_time = time.monotonic()
        self.is_pinned = False

    @property
    def end_pos(self) -> int:
        return self.start_pos + self.token_count

    @property
    def is_full(self) -> bool:
        return self.token_count >= self.block_size

    @property
    def size_bytes(self) -> int:
        """Total memory consumed by K and V in this block."""
        if self.token_count == 0:
            return 0
        if self.k_device is not None and hasattr(self.k_device, "nbytes"):
            return int(self.k_device.nbytes + self.v_device.nbytes)
        # 2 tensors * num_kv_heads * token_count * head_dim * bytes_per_element
        bytes_per_elem = 2 if "16" in self.dtype_str else 4
        return 2 * self.num_kv_heads * self.token_count * self.head_dim * bytes_per_elem

    @property
    def metadata(self) -> KVBlockMetadata:
        return KVBlockMetadata(
            block_id=self.block_id,
            layer_idx=self.layer_idx,
            block_idx=self.block_idx,
            start_pos=self.start_pos,
            end_pos=self.end_pos,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            token_count=self.token_count,
            size_bytes=self.size_bytes,
            residency_state=self.residency_state,
            last_access_time=self.last_access_time,
            is_pinned=self.is_pinned,
            dtype_str=self.dtype_str,
        )

    def touch(self) -> None:
        self.last_access_time = time.monotonic()

    def quantize(self, bits: int = 8, group_size: int = 32) -> None:
        """Quantize resident device tensors to reduce KV memory."""
        if self.k_device is not None:
            from llmrt.models.quantization import quantize_array, QuantizedWeight
            if not isinstance(self.k_device, QuantizedWeight):
                try:
                    import mlx.core as mx
                    if isinstance(self.k_device, mx.array):
                        effective_group_size = min(group_size, self.head_dim)
                        self.k_device = quantize_array(self.k_device, group_size=effective_group_size, bits=bits)
                        self.v_device = quantize_array(self.v_device, group_size=effective_group_size, bits=bits)
                except ImportError:
                    pass

    def dequantize(self) -> None:
        """Dequantize resident device tensors back to floating point."""
        if self.k_device is not None:
            from llmrt.models.quantization import dequantize_weight, QuantizedWeight
            if isinstance(self.k_device, QuantizedWeight):
                self.k_device = dequantize_weight(self.k_device)
                self.v_device = dequantize_weight(self.v_device)

    def evict_to_host(self) -> int:
        """Evict device tensors to host RAM bytes. Returns freed device bytes."""
        if self.residency_state != KVResidencyState.DEVICE:
            return 0

        freed = self.size_bytes
        if self.k_device is not None:
            self.dequantize()
        if self.k_device is not None and hasattr(self.k_device, "nbytes"):
            import mlx.core as mx
            mx.eval(self.k_device)
            mx.eval(self.v_device)
            self.k_host = bytes(memoryview(self.k_device))
            self.v_host = bytes(memoryview(self.v_device))
            self.k_device = None
            self.v_device = None
        elif isinstance(self.k_device, list):
            # CPU fallback: already on host
            self.k_host = b"cpu_list"
            self.v_host = b"cpu_list"

        self.residency_state = KVResidencyState.HOST
        return freed

    def reload_to_device(self) -> int:
        """Reload block from host RAM to device memory. Returns reloaded device bytes."""
        if self.residency_state == KVResidencyState.DEVICE:
            return 0
        if self.k_host is None or self.v_host is None:
            raise KVMemoryError(f"Block {self.block_id} has no host data to reload")

        if self.k_host != b"cpu_list":
            import mlx.core as mx
            dtype = mx.bfloat16 if "bfloat16" in self.dtype_str else (mx.float16 if "16" in self.dtype_str else mx.float32)
            k_arr = mx.array(memoryview(self.k_host), dtype=mx.uint8).view(dtype).reshape(self.num_kv_heads, self.token_count, self.head_dim)
            v_arr = mx.array(memoryview(self.v_host), dtype=mx.uint8).view(dtype).reshape(self.num_kv_heads, self.token_count, self.head_dim)
            mx.eval(k_arr)
            mx.eval(v_arr)
            self.k_device = k_arr
            self.v_device = v_arr
        else:
            # CPU fallback restoration
            pass

        self.residency_state = KVResidencyState.DEVICE
        self.touch()
        return self.size_bytes


from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
import logging
import math
from threading import Lock
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)


class KVResidencyState(str, Enum):
    HOST = "host"
    RELOAD_PENDING = "reload_pending"
    RELOADING = "reloading"
    DEVICE = "device"
    EVICT_PENDING = "evict_pending"
    EVICTING = "evicting"
    EVICTED = "evicted"


class KVMemoryError(RuntimeError):
    """Raised when KV memory allocation or residency management fails."""
    pass


@dataclass
class KVTransferEvent:
    """Explicit trace event for KV transfers and computation."""
    event_type: str  # KV_RELOAD, KV_EVICT, COMPUTE, METAL_SUBMIT, METAL_EXEC
    block_id: str
    layer_idx: int
    timestamp: float
    duration_s: float = 0.0
    bytes_transferred: int = 0
    thread_id: str = "main"
    command_queue: str | None = None
    command_buffer_id: int | None = None
    command_encoder: str | None = None
    gpu_start: float | None = None
    gpu_end: float | None = None
    cpu_submit: float | None = None
    cpu_wait: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "block_id": self.block_id,
            "layer_idx": self.layer_idx,
            "timestamp": self.timestamp,
            "duration_s": self.duration_s,
            "bytes_transferred": self.bytes_transferred,
            "thread_id": self.thread_id,
            "command_queue": self.command_queue,
            "command_buffer_id": self.command_buffer_id,
            "command_encoder": self.command_encoder,
            "gpu_start": self.gpu_start,
            "gpu_end": self.gpu_end,
            "cpu_submit": self.cpu_submit,
            "cpu_wait": self.cpu_wait,
        }


@dataclass
class KVBlockMetadata:
    """Metadata tracking a single KV cache block."""
    block_id: str
    layer_idx: int
    block_idx: int
    start_pos: int
    end_pos: int  # exclusive
    num_kv_heads: int
    head_dim: int
    token_count: int
    size_bytes: int
    residency_state: KVResidencyState
    last_access_time: float
    is_pinned: bool = False
    dtype_str: str = "bfloat16"

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "layer_idx": self.layer_idx,
            "block_idx": self.block_idx,
            "start_pos": self.start_pos,
            "end_pos": self.end_pos,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "token_count": self.token_count,
            "size_bytes": self.size_bytes,
            "residency_state": self.residency_state.value,
            "last_access_time": self.last_access_time,
            "is_pinned": self.is_pinned,
            "dtype_str": self.dtype_str,
        }


class KVBlock:
    """A discrete block of Key and Value tensors spanning up to block_size tokens."""

    def __init__(
        self,
        block_id: str,
        layer_idx: int,
        block_idx: int,
        start_pos: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        dtype_str: str = "bfloat16",
    ) -> None:
        self.block_id = block_id
        self.layer_idx = layer_idx
        self.block_idx = block_idx
        self.start_pos = start_pos
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.dtype_str = dtype_str

        # Tokens currently held in this block (<= block_size)
        self.token_count: int = 0

        # Device tensors (MLX or CPU list)
        self.k_device: Any = None
        self.v_device: Any = None

        # Host serialized storage (when evicted from device)
        self.k_host: bytes | None = None
        self.v_host: bytes | None = None

        self.residency_state = KVResidencyState.DEVICE
        self.last_access_time = time.monotonic()
        self.is_pinned = False

    @property
    def end_pos(self) -> int:
        return self.start_pos + self.token_count

    @property
    def is_full(self) -> bool:
        return self.token_count >= self.block_size

    @property
    def size_bytes(self) -> int:
        """Total memory consumed by K and V in this block."""
        if self.token_count == 0:
            return 0
        if self.k_device is not None and hasattr(self.k_device, "nbytes"):
            return int(self.k_device.nbytes + self.v_device.nbytes)
        bytes_per_elem = 2 if "16" in self.dtype_str else 4
        return 2 * self.num_kv_heads * self.token_count * self.head_dim * bytes_per_elem

    @property
    def metadata(self) -> KVBlockMetadata:
        return KVBlockMetadata(
            block_id=self.block_id,
            layer_idx=self.layer_idx,
            block_idx=self.block_idx,
            start_pos=self.start_pos,
            end_pos=self.end_pos,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            token_count=self.token_count,
            size_bytes=self.size_bytes,
            residency_state=self.residency_state,
            last_access_time=self.last_access_time,
            is_pinned=self.is_pinned,
            dtype_str=self.dtype_str,
        )

    def touch(self) -> None:
        self.last_access_time = time.monotonic()

    def quantize(self, bits: int = 8, group_size: int = 32) -> None:
        """Quantize resident device tensors to reduce KV memory."""
        if self.k_device is not None:
            from llmrt.models.quantization import quantize_array, QuantizedWeight
            if not isinstance(self.k_device, QuantizedWeight):
                try:
                    import mlx.core as mx
                    if isinstance(self.k_device, mx.array):
                        effective_group_size = min(group_size, self.head_dim)
                        self.k_device = quantize_array(self.k_device, group_size=effective_group_size, bits=bits)
                        self.v_device = quantize_array(self.v_device, group_size=effective_group_size, bits=bits)
                except ImportError:
                    pass

    def dequantize(self) -> None:
        """Dequantize resident device tensors back to floating point."""
        if self.k_device is not None:
            from llmrt.models.quantization import dequantize_weight, QuantizedWeight
            if isinstance(self.k_device, QuantizedWeight):
                self.k_device = dequantize_weight(self.k_device)
                self.v_device = dequantize_weight(self.v_device)

    def transition_state(self, to_state: KVResidencyState) -> None:
        """Enforce deterministic valid state transitions."""
        from_state = self.residency_state
        valid_transitions = {
            KVResidencyState.DEVICE: {KVResidencyState.EVICT_PENDING, KVResidencyState.EVICTING, KVResidencyState.HOST, KVResidencyState.EVICTED},
            KVResidencyState.HOST: {KVResidencyState.RELOAD_PENDING, KVResidencyState.RELOADING, KVResidencyState.DEVICE},
            KVResidencyState.EVICTED: {KVResidencyState.RELOAD_PENDING, KVResidencyState.RELOADING, KVResidencyState.DEVICE},
            KVResidencyState.RELOAD_PENDING: {KVResidencyState.RELOADING, KVResidencyState.DEVICE, KVResidencyState.HOST},
            KVResidencyState.RELOADING: {KVResidencyState.DEVICE, KVResidencyState.HOST},
            KVResidencyState.EVICT_PENDING: {KVResidencyState.EVICTING, KVResidencyState.HOST, KVResidencyState.DEVICE},
            KVResidencyState.EVICTING: {KVResidencyState.HOST, KVResidencyState.EVICTED, KVResidencyState.DEVICE},
        }
        if to_state not in valid_transitions.get(from_state, set()) and from_state != to_state:
            raise KVMemoryError(f"Illegal KV residency state transition: {from_state.value} -> {to_state.value} for block {self.block_id}")
        self.residency_state = to_state

    def evict_to_host(self) -> int:
        """Evict device tensors to host RAM bytes. Returns freed device bytes."""
        if self.residency_state not in (KVResidencyState.DEVICE, KVResidencyState.EVICT_PENDING, KVResidencyState.EVICTING):
            return 0

        freed = self.size_bytes
        if self.k_device is not None:
            self.dequantize()
        if self.k_device is not None and hasattr(self.k_device, "nbytes"):
            import mlx.core as mx
            mx.eval(self.k_device)
            mx.eval(self.v_device)
            self.k_host = bytes(memoryview(self.k_device))
            self.v_host = bytes(memoryview(self.v_device))
            self.k_device = None
            self.v_device = None
        elif isinstance(self.k_device, list):
            self.k_host = b"cpu_list"
            self.v_host = b"cpu_list"

        self.transition_state(KVResidencyState.HOST)
        return freed

    def reload_to_device(self) -> int:
        """Reload block from host RAM to device memory. Returns reloaded device bytes."""
        if self.residency_state == KVResidencyState.DEVICE:
            return 0
        if self.k_host is None or self.v_host is None:
            raise KVMemoryError(f"Block {self.block_id} has no host data to reload")

        if self.k_host != b"cpu_list":
            import mlx.core as mx
            dtype = mx.bfloat16 if "bfloat16" in self.dtype_str else (mx.float16 if "16" in self.dtype_str else mx.float32)
            k_arr = mx.array(memoryview(self.k_host), dtype=mx.uint8).view(dtype).reshape(self.num_kv_heads, self.token_count, self.head_dim)
            v_arr = mx.array(memoryview(self.v_host), dtype=mx.uint8).view(dtype).reshape(self.num_kv_heads, self.token_count, self.head_dim)
            mx.eval(k_arr, v_arr)
            if hasattr(mx, "synchronize"):
                mx.synchronize()
            self.k_device = k_arr
            self.v_device = v_arr
        else:
            pass

        self.transition_state(KVResidencyState.DEVICE)
        self.touch()
        return self.size_bytes


class KVResidencyManager:
    """Coordinates KV cache blocks, memory accounting, residency states, async transfers, and double buffering."""

    def __init__(
        self,
        kv_budget_bytes: int | None = None,
        block_size: int = 16,
        max_transfer_workers: int = 2,
        io_delay_ms: float = 0.0,
    ) -> None:
        self.kv_budget_bytes = kv_budget_bytes
        self.block_size = block_size
        self.max_transfer_workers = max_transfer_workers
        self.io_delay_ms = io_delay_ms

        # Registered blocks: block_id -> KVBlock
        self._blocks: dict[str, KVBlock] = {}
        self._lock = Lock()
        self._is_closed = False

        # Asynchronous transfer infrastructure
        self._executor = ThreadPoolExecutor(
            max_workers=max_transfer_workers, thread_name_prefix="KVTransferWorker"
        )
        self._reload_in_flight: dict[str, Future[KVBlock]] = {}
        self._evict_in_flight: dict[str, Future[int]] = {}

        # Double-buffer working sets: set name -> set of block_ids
        self._working_sets: dict[str, set[str]] = {
            "A": set(),
            "B": set(),
        }

        # Event trace for M10 overlap validation
        self.event_trace: list[KVTransferEvent] = []

        # Telemetry & Accounting
        self.allocated_bytes: int = 0
        self.resident_bytes: int = 0
        self.pending_reload_bytes: int = 0
        self.pending_evict_bytes: int = 0
        self.peak_resident_bytes: int = 0
        self.peak_inflight_bytes: int = 0

        self.evicted_bytes: int = 0
        self.reloaded_bytes: int = 0
        self.eviction_events: int = 0
        self.reload_events: int = 0
        self.blocks_allocated: int = 0

        self.reload_submitted: int = 0
        self.reload_deduplicated: int = 0
        self.reload_completed: int = 0

        self.evict_submitted: int = 0
        self.evict_deduplicated: int = 0
        self.evict_completed: int = 0

    @property
    def total_tokens_cached(self) -> int:
        with self._lock:
            return sum(b.token_count for b in self._blocks.values())

    @property
    def transfer_inflight_bytes(self) -> int:
        with self._lock:
            return self.pending_reload_bytes + self.pending_evict_bytes

    def record_compute_event(self, layer_idx: int, start_time: float, end_time: float) -> None:
        """Log a compute interval for overlap tracing."""
        with self._lock:
            self.event_trace.append(
                KVTransferEvent(
                    event_type="COMPUTE",
                    block_id=f"layer_{layer_idx}_compute",
                    layer_idx=layer_idx,
                    timestamp=start_time,
                    duration_s=end_time - start_time,
                    bytes_transferred=0,
                    thread_id="main",
                )
            )

    def create_block(
        self,
        layer_idx: int,
        block_idx: int,
        start_pos: int,
        num_kv_heads: int,
        head_dim: int,
        dtype_str: str = "bfloat16",
    ) -> KVBlock:
        block_id = f"kv_l{layer_idx}_b{block_idx}"
        block = KVBlock(
            block_id=block_id,
            layer_idx=layer_idx,
            block_idx=block_idx,
            start_pos=start_pos,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            block_size=self.block_size,
            dtype_str=dtype_str,
        )
        with self._lock:
            self._blocks[block_id] = block
            self.blocks_allocated += 1
        return block

    def register_allocation(self, bytes_added: int) -> None:
        """Account for newly appended tokens in device memory."""
        with self._lock:
            self.allocated_bytes += bytes_added
            self.resident_bytes += bytes_added
            if self.resident_bytes > self.peak_resident_bytes:
                self.peak_resident_bytes = self.resident_bytes

        if self.kv_budget_bytes is not None and self.resident_bytes > self.kv_budget_bytes:
            self.enforce_budget()

    def enforce_budget(self, required_extra_bytes: int = 0) -> None:
        """Evict eligible unpinned blocks to host memory until resident_bytes fits budget."""
        if self.kv_budget_bytes is None:
            return

        with self._lock:
            target = self.kv_budget_bytes - required_extra_bytes
            if target < 0:
                raise KVMemoryError(
                    f"Requested allocation {required_extra_bytes} bytes exceeds total KV budget {self.kv_budget_bytes} bytes"
                )

            while self.resident_bytes > target:
                candidates = [
                    b for b in self._blocks.values()
                    if b.residency_state == KVResidencyState.DEVICE and not b.is_pinned and b.token_count > 0
                ]
                if not candidates:
                    break

                candidates.sort(key=lambda b: b.last_access_time)
                victim = candidates[0]
                freed = victim.evict_to_host()
                self.resident_bytes -= freed
                self.evicted_bytes += freed
                self.eviction_events += 1
                logger.debug("Evicted KV block '%s' (%d bytes) to host memory", victim.block_id, freed)

    # ------------------------------------------------------------------
    # Asynchronous KV Transfer Interface (M10)
    # ------------------------------------------------------------------

    def prefetch_page(self, block_or_id: KVBlock | str) -> Future[KVBlock] | None:
        """Submit an asynchronous reload request for a single KV page.

        Returns a Future[KVBlock] if submitted or currently in-flight,
        or None if the block is already resident on device.
        Deduplicates concurrent requests for the same page.
        """
        block_id = block_or_id.block_id if isinstance(block_or_id, KVBlock) else block_or_id
        with self._lock:
            if self._is_closed:
                return None

            block = self._blocks.get(block_id)
            if block is None:
                raise KeyError(f"KVBlock '{block_id}' not found in residency manager")

            # If already resident, return None (submit != wait)
            if block.residency_state == KVResidencyState.DEVICE:
                return None

            # Deduplication: reuse existing in-flight future
            if block_id in self._reload_in_flight:
                self.reload_deduplicated += 1
                return self._reload_in_flight[block_id]

            # Mark state as reload pending
            block.transition_state(KVResidencyState.RELOAD_PENDING)
            self.reload_submitted += 1
            b_size = block.size_bytes
            self.pending_reload_bytes += b_size
            curr_inflight = self.pending_reload_bytes + self.pending_evict_bytes
            if curr_inflight > self.peak_inflight_bytes:
                self.peak_inflight_bytes = curr_inflight

            future: Future[KVBlock] = Future()
            self._reload_in_flight[block_id] = future

        self._executor.submit(self._async_reload_task, block, future)
        return future

    def _async_reload_task(self, block: KVBlock, future: Future[KVBlock]) -> None:
        t0 = time.perf_counter()
        try:
            with self._lock:
                block.transition_state(KVResidencyState.RELOADING)

            if self.io_delay_ms > 0:
                time.sleep(self.io_delay_ms / 1000.0)

            # Reload host data into device tensors
            reloaded = block.reload_to_device()
            dur = time.perf_counter() - t0

            with self._lock:
                self.resident_bytes += reloaded
                self.reloaded_bytes += reloaded
                self.reload_events += 1
                self.reload_completed += 1
                self.pending_reload_bytes -= block.size_bytes
                if self.resident_bytes > self.peak_resident_bytes:
                    self.peak_resident_bytes = self.resident_bytes
                self._reload_in_flight.pop(block.block_id, None)

                self.event_trace.append(
                    KVTransferEvent(
                        event_type="KV_RELOAD",
                        block_id=block.block_id,
                        layer_idx=block.layer_idx,
                        timestamp=t0,
                        duration_s=dur,
                        bytes_transferred=reloaded,
                        thread_id="KVTransferWorker",
                    )
                )

            future.set_result(block)
        except Exception as e:
            with self._lock:
                self.pending_reload_bytes -= block.size_bytes
                self._reload_in_flight.pop(block.block_id, None)
                block.residency_state = KVResidencyState.HOST
            future.set_exception(e)

    def wait_for_page(self, block_or_id: KVBlock | str) -> KVBlock:
        """Wait for an in-flight reload to finish, or demand-reload synchronously."""
        block_id = block_or_id.block_id if isinstance(block_or_id, KVBlock) else block_or_id
        with self._lock:
            block = self._blocks.get(block_id)
            if block is None:
                raise KeyError(f"KVBlock '{block_id}' not found")

            if block.residency_state == KVResidencyState.DEVICE:
                return block

            future = self._reload_in_flight.get(block_id)

        if future is not None:
            return future.result()

        # If not already submitted asynchronously, perform synchronous reload
        f = self.prefetch_page(block)
        if f is not None:
            return f.result()
        return block

    def prefetch_layer(self, layer_idx: int) -> list[Future[KVBlock]]:
        """Asynchronously prefetch all pages for layer_idx."""
        with self._lock:
            blocks = [
                b for b in self._blocks.values()
                if b.layer_idx == layer_idx and b.token_count > 0 and b.residency_state != KVResidencyState.DEVICE
            ]
        futures: list[Future[KVBlock]] = []
        for b in blocks:
            fut = self.prefetch_page(b)
            if fut is not None:
                futures.append(fut)
        return futures

    def evict_page_async(self, block_or_id: KVBlock | str) -> Future[int] | None:
        """Asynchronously evict a block to host RAM."""
        block_id = block_or_id.block_id if isinstance(block_or_id, KVBlock) else block_or_id
        with self._lock:
            block = self._blocks.get(block_id)
            if block is None or block.residency_state not in (KVResidencyState.DEVICE, KVResidencyState.EVICT_PENDING):
                return None

            if block.is_pinned:
                return None

            if block_id in self._evict_in_flight:
                self.evict_deduplicated += 1
                return self._evict_in_flight[block_id]

            block.transition_state(KVResidencyState.EVICT_PENDING)
            self.evict_submitted += 1
            b_size = block.size_bytes
            self.pending_evict_bytes += b_size

            fut: Future[int] = Future()
            self._evict_in_flight[block_id] = fut

        self._executor.submit(self._async_evict_task, block, fut)
        return fut

    def _async_evict_task(self, block: KVBlock, future: Future[int]) -> None:
        t0 = time.perf_counter()
        try:
            with self._lock:
                block.transition_state(KVResidencyState.EVICTING)

            if self.io_delay_ms > 0:
                time.sleep(self.io_delay_ms / 1000.0)

            freed = block.evict_to_host()
            dur = time.perf_counter() - t0

            with self._lock:
                self.resident_bytes -= freed
                self.evicted_bytes += freed
                self.eviction_events += 1
                self.evict_completed += 1
                self.pending_evict_bytes -= freed
                self._evict_in_flight.pop(block.block_id, None)

                self.event_trace.append(
                    KVTransferEvent(
                        event_type="KV_EVICT",
                        block_id=block.block_id,
                        layer_idx=block.layer_idx,
                        timestamp=t0,
                        duration_s=dur,
                        bytes_transferred=freed,
                        thread_id="KVTransferWorker",
                    )
                )

            future.set_result(freed)
        except Exception as e:
            with self._lock:
                self.pending_evict_bytes -= block.size_bytes
                self._evict_in_flight.pop(block.block_id, None)
                block.residency_state = KVResidencyState.DEVICE
            future.set_exception(e)

    # ------------------------------------------------------------------
    # Double Buffering Working Sets
    # ------------------------------------------------------------------

    def assign_working_set(self, set_name: str, block_ids: list[str]) -> None:
        with self._lock:
            self._working_sets[set_name] = set(block_ids)

    def prefetch_working_set(self, set_name: str) -> list[Future[KVBlock]]:
        with self._lock:
            b_ids = list(self._working_sets.get(set_name, set()))
        futures: list[Future[KVBlock]] = []
        for bid in b_ids:
            fut = self.prefetch_page(bid)
            if fut is not None:
                futures.append(fut)
        return futures

    def wait_working_set(self, set_name: str) -> list[KVBlock]:
        with self._lock:
            b_ids = list(self._working_sets.get(set_name, set()))
        return [self.wait_for_page(bid) for bid in b_ids]

    def evict_working_set_async(self, set_name: str) -> list[Future[int]]:
        with self._lock:
            b_ids = list(self._working_sets.get(set_name, set()))
        futures: list[Future[int]] = []
        for bid in b_ids:
            fut = self.evict_page_async(bid)
            if fut is not None:
                futures.append(fut)
        return futures

    # ------------------------------------------------------------------
    # Synchronous Fallback / Layer Residency
    # ------------------------------------------------------------------

    def ensure_layer_resident(self, layer_idx: int) -> None:
        """Ensure all KV blocks for layer_idx are resident on device before attention runs."""
        with self._lock:
            layer_blocks = [
                b for b in self._blocks.values()
                if b.layer_idx == layer_idx and b.token_count > 0
            ]
            needed_bytes = sum(b.size_bytes for b in layer_blocks if b.residency_state != KVResidencyState.DEVICE)

        if needed_bytes > 0 and self.kv_budget_bytes is not None:
            for b in layer_blocks:
                b.is_pinned = True
            try:
                self.enforce_budget(required_extra_bytes=needed_bytes)
            finally:
                for b in layer_blocks:
                    b.is_pinned = False

        for b in layer_blocks:
            self.wait_for_page(b)

    def pin_layer(self, layer_idx: int) -> None:
        with self._lock:
            for b in self._blocks.values():
                if b.layer_idx == layer_idx:
                    b.is_pinned = True

    def unpin_layer(self, layer_idx: int) -> None:
        with self._lock:
            for b in self._blocks.values():
                if b.layer_idx == layer_idx:
                    b.is_pinned = False

    def reset(self) -> None:
        """Clear all blocks, cancel pending in-flight tracking, and reset counters."""
        with self._lock:
            self._reload_in_flight.clear()
            self._evict_in_flight.clear()
            self._working_sets["A"].clear()
            self._working_sets["B"].clear()
            self._blocks.clear()
            self.event_trace.clear()

            self.allocated_bytes = 0
            self.resident_bytes = 0
            self.pending_reload_bytes = 0
            self.pending_evict_bytes = 0
            self.peak_resident_bytes = 0
            self.peak_inflight_bytes = 0

            self.evicted_bytes = 0
            self.reloaded_bytes = 0
            self.eviction_events = 0
            self.reload_events = 0
            self.blocks_allocated = 0

            self.reload_submitted = 0
            self.reload_deduplicated = 0
            self.reload_completed = 0

            self.evict_submitted = 0
            self.evict_deduplicated = 0
            self.evict_completed = 0

    def shutdown(self) -> None:
        """Gracefully shut down transfer executor."""
        with self._lock:
            self._is_closed = True
        self._executor.shutdown(wait=True)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "kv_budget_bytes": self.kv_budget_bytes,
                "kv_allocated_bytes": self.allocated_bytes,
                "kv_resident_bytes": self.resident_bytes,
                "kv_pending_reload_bytes": self.pending_reload_bytes,
                "kv_pending_evict_bytes": self.pending_evict_bytes,
                "kv_transfer_inflight_bytes": self.pending_reload_bytes + self.pending_evict_bytes,
                "kv_peak_bytes": self.peak_resident_bytes,
                "kv_peak_inflight_bytes": self.peak_inflight_bytes,
                "kv_evicted_bytes": self.evicted_bytes,
                "kv_reloaded_bytes": self.reloaded_bytes,
                "kv_eviction_events": self.eviction_events,
                "kv_reload_events": self.reload_events,
                "kv_reload_submitted": self.reload_submitted,
                "kv_reload_deduplicated": self.reload_deduplicated,
                "kv_reload_completed": self.reload_completed,
                "kv_evict_submitted": self.evict_submitted,
                "kv_evict_deduplicated": self.evict_deduplicated,
                "kv_evict_completed": self.evict_completed,
                "kv_blocks_count": len(self._blocks),
                "kv_tokens_cached": sum(b.token_count for b in self._blocks.values()),
                "event_trace_count": len(self.event_trace),
            }

