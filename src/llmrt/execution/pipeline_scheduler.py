"""M17 — Double-Buffered Pipelined Weight Scheduler.

Coordinates:
- STAGING_A and STAGING_B logical double-buffer slots
- Temporal overlap: Asynchronously staging layer L+1 weights while layer L is computing
- Memory budget tracking: resident_bytes + staging_bytes + inflight_bytes <= budget
- Dynamic lookahead (0=no prefetch, 1=next layer, 2=next 2 layers)
- Failure/recovery and prefetch wait accounting
- Pipeline telemetry for m17_trace.json
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
from threading import Lock, RLock
import time
from typing import Any, Callable

from llmrt.device.buffer import DeviceBuffer, DeviceMemoryError
from llmrt.device.manager import DeviceMemoryManager
from llmrt.execution.working_set import (
    LayerWorkingSet,
    PrefetchState,
    TensorResidencyClass,
)
from llmrt.memory.manager import MemoryManager
from llmrt.models.manifest import ModelManifest

logger = logging.getLogger(__name__)


@dataclass
class LayerPipelineTrace:
    layer_id: int
    weight_prefetch_start: float = 0.0
    weight_prefetch_end: float = 0.0
    compute_start: float = 0.0
    compute_end: float = 0.0
    prefetch_ready_before_compute_end: bool = False
    prefetch_wait_ms: float = 0.0
    resident_before_compute: int = 0
    resident_after_compute: int = 0
    eviction_time: float = 0.0
    inflight_bytes: int = 0
    resident_bytes: int = 0
    staging_slot: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "weight_prefetch_start": self.weight_prefetch_start,
            "weight_prefetch_end": self.weight_prefetch_end,
            "compute_start": self.compute_start,
            "compute_end": self.compute_end,
            "prefetch_ready_before_compute_end": self.prefetch_ready_before_compute_end,
            "prefetch_wait_ms": self.prefetch_wait_ms,
            "resident_before_compute": self.resident_before_compute,
            "resident_after_compute": self.resident_after_compute,
            "eviction_time": self.eviction_time,
            "inflight_bytes": self.inflight_bytes,
            "resident_bytes": self.resident_bytes,
            "staging_slot": self.staging_slot,
        }


@dataclass
class HeadroomTelemetry:
    total_capacity_bytes: int
    static_bytes: int
    kv_budget_bytes: int
    layer_working_set_bytes: int
    streamable_headroom_bytes: int
    headroom_ratio: float
    can_double_buffer: bool
    effective_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_capacity_bytes": self.total_capacity_bytes,
            "static_bytes": self.static_bytes,
            "kv_budget_bytes": self.kv_budget_bytes,
            "layer_working_set_bytes": self.layer_working_set_bytes,
            "streamable_headroom_bytes": self.streamable_headroom_bytes,
            "headroom_ratio": self.headroom_ratio,
            "can_double_buffer": self.can_double_buffer,
            "effective_mode": self.effective_mode,
        }


class PipelineScheduler:
    """Double-buffered layer-weight pipeline scheduler with adaptive headroom awareness.

    Manages two logical staging slots:
      STAGING_A, STAGING_B
    Overlaps staging of Layer L+1 with MLX execution of Layer L when headroom allows,
    and dynamically falls back to thrash-free demand streaming when headroom < 2x layer working set.
    """

    def __init__(
        self,
        num_layers: int,
        manifest: ModelManifest,
        memory_manager: MemoryManager,
        lookahead: int = 1,
        weight_budget_bytes: int | None = None,
        max_workers: int = 2,
        mode: str = "adaptive",
        kv_budget_bytes: int = 0,
        quantize_weights: bool = False,
        quant_bits: int = 4,
        quant_group_size: int = 64,
    ) -> None:
        self.num_layers = num_layers
        self.manifest = manifest
        self.memory_manager = memory_manager
        self.lookahead = lookahead  # 0, 1, or 2
        self.mode = mode.lower()    # "adaptive", "pipelined", "synchronous"
        self.kv_budget_bytes = kv_budget_bytes
        self.quantize_weights = quantize_weights
        self.quant_bits = quant_bits
        self.quant_group_size = quant_group_size
        self.weight_budget_bytes = weight_budget_bytes or (
            memory_manager.device.capacity_bytes if memory_manager.device else 1024 * 1024 * 1024
        )

        self._lock = RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="PipelineStagingWorker"
        )
        self._closed = False

        # Double-buffer slot occupancy: maps slot_name -> layer_id or None
        self._staging_slots: dict[str, int | None] = {
            "STAGING_A": None,
            "STAGING_B": None,
        }

        # Initialize LayerWorkingSet for each layer
        self.working_sets: list[LayerWorkingSet] = []
        self._calc_layer_working_sets()

        # Compute headroom telemetry and verify double-buffering viability
        self.headroom_telemetry = self._calc_headroom_telemetry()

        # In-flight prefetch futures: layer_id -> Future[dict[str, DeviceBuffer]]
        self._in_flight_layers: dict[int, Future[dict[str, DeviceBuffer]]] = {}

        # Telemetry & traces
        self.traces: list[LayerPipelineTrace] = []
        self.stats = {
            "total_prefetches": 0,
            "useful_prefetches": 0,
            "wasted_prefetches": 0,
            "late_prefetches": 0,
            "fully_hidden_prefetches": 0,
            "partially_hidden_prefetches": 0,
            "total_prefetch_wait_ms": 0.0,
            "total_transfer_bytes": 0,
            "evictions": 0,
            "reloads": 0,
            "deferred_prefetches": 0,
        }

    def _calc_headroom_telemetry(self) -> HeadroomTelemetry:
        """Compute available streamable headroom and determine whether double buffering is viable."""
        tensors = getattr(self.manifest, "tensors", [])
        static_bytes = sum(
            getattr(t, "nbytes", 0)
            for t in tensors
            if not t.name.startswith("model.layers.")
        )
        max_layer_bytes = max((ws.logical_bytes for ws in self.working_sets), default=0)
        total_cap = self.weight_budget_bytes
        streamable_headroom = max(0, total_cap - static_bytes - self.kv_budget_bytes)

        ratio = streamable_headroom / max_layer_bytes if max_layer_bytes > 0 else 999.0
        can_db = ratio >= 2.0

        if self.mode == "adaptive":
            eff_mode = "PIPELINED_DOUBLE_BUFFER" if can_db else "SYNCHRONOUS_SAFE"
        elif self.mode == "pipelined":
            eff_mode = "PIPELINED_DOUBLE_BUFFER"
        else:
            eff_mode = "SYNCHRONOUS"

        return HeadroomTelemetry(
            total_capacity_bytes=total_cap,
            static_bytes=static_bytes,
            kv_budget_bytes=self.kv_budget_bytes,
            layer_working_set_bytes=max_layer_bytes,
            streamable_headroom_bytes=streamable_headroom,
            headroom_ratio=ratio,
            can_double_buffer=can_db,
            effective_mode=eff_mode,
        )

    def _calc_layer_working_sets(self) -> None:
        """Analyze manifest to compute logical byte requirements per layer."""
        tensors = getattr(self.manifest, "tensors", [])
        tensor_meta_map = {t.name: t for t in tensors}

        for L in range(self.num_layers):
            ws = LayerWorkingSet(layer_id=L)
            if tensors:
                filtered_names: dict[str, str] = {}
                for role, t_name in ws.tensor_names.items():
                    resolved = t_name if t_name in tensor_meta_map else (
                        f"language_model.{t_name}" if f"language_model.{t_name}" in tensor_meta_map else None
                    )
                    if resolved or (
                        self.memory_manager.packed_registry is not None
                        and self.memory_manager.packed_registry.has(t_name)
                    ):
                        filtered_names[role] = resolved or t_name

                for pfx in (f"model.layers.{L}", f"language_model.model.layers.{L}"):
                    if "qkv" not in filtered_names:
                        for proj in ("q_proj", "k_proj", "v_proj"):
                            cand = f"{pfx}.self_attn.{proj}.weight"
                            if cand in tensor_meta_map:
                                filtered_names[proj] = cand
                    for gate_cand in (
                        f"{pfx}.mlp.gate.weight",
                        f"{pfx}.mlp.router.weight",
                        f"{pfx}.block_sparse_moe.gate.weight",
                    ):
                        if gate_cand in tensor_meta_map:
                            filtered_names["gate"] = gate_cand
                    for norm_cand in (
                        f"{pfx}.self_attn.q_norm.weight",
                        f"{pfx}.self_attn.k_norm.weight",
                    ):
                        if norm_cand in tensor_meta_map:
                            role = "q_norm" if "q_norm" in norm_cand else "k_norm"
                            filtered_names[role] = norm_cand

                if filtered_names:
                    ws.tensor_names = filtered_names

            total_bytes = 0
            for role, t_name in ws.tensor_names.items():
                if t_name in tensor_meta_map:
                    t_meta = tensor_meta_map[t_name]
                    nbytes = getattr(t_meta, "nbytes", 0)
                    if self.quantize_weights and len(getattr(t_meta, "shape", ())) >= 2:
                        from llmrt.models.quantization import estimate_quantized_nbytes
                        nbytes = estimate_quantized_nbytes(t_meta.shape, self.quant_group_size, self.quant_bits)
                    total_bytes += nbytes
                elif self.memory_manager.packed_registry is not None:
                    packed_meta = self.memory_manager.packed_registry.get(t_name)
                    if packed_meta is not None:
                        nbytes = packed_meta.nbytes
                        if self.quantize_weights and len(getattr(packed_meta, "shape", ())) >= 2:
                            from llmrt.models.quantization import estimate_quantized_nbytes
                            nbytes = estimate_quantized_nbytes(packed_meta.shape, self.quant_group_size, self.quant_bits)
                        total_bytes += nbytes
            ws.logical_bytes = total_bytes
            self.working_sets.append(ws)

    def _acquire_staging_slot(self, layer_id: int) -> str | None:
        """Assign an available staging slot (STAGING_A or STAGING_B) for layer."""
        with self._lock:
            # Check if layer already has a slot
            for slot, occupant in self._staging_slots.items():
                if occupant == layer_id:
                    return slot

            # Alternate or take free slot
            preferred_slot = "STAGING_A" if (layer_id % 2 == 0) else "STAGING_B"
            if self._staging_slots[preferred_slot] is None:
                self._staging_slots[preferred_slot] = layer_id
                return preferred_slot

            other_slot = "STAGING_B" if preferred_slot == "STAGING_A" else "STAGING_A"
            if self._staging_slots[other_slot] is None:
                self._staging_slots[other_slot] = layer_id
                return other_slot

            # If both occupied, can we reuse slot of an already completed/evicted layer?
            for s, occ in list(self._staging_slots.items()):
                if occ is not None and occ < layer_id - 1:
                    # Previous layer is done
                    self._staging_slots[s] = layer_id
                    return s

            return None

    def _release_staging_slot(self, layer_id: int) -> None:
        """Release staging slot occupied by layer_id."""
        with self._lock:
            for slot, occupant in self._staging_slots.items():
                if occupant == layer_id:
                    self._staging_slots[slot] = None

    def prefetch_layer(self, layer_id: int) -> Future[dict[str, DeviceBuffer]] | None:
        """Asynchronously stage all weights for layer_id.

        Does not block the caller. Returns Future or None if already staged/resident.
        """
        if self.lookahead == 0:
            return None

        if layer_id < 0 or layer_id >= self.num_layers:
            return None

        ws = self.working_sets[layer_id]

        with self._lock:
            if self._closed:
                return None

            # 1. Adaptive gating: if headroom does not accommodate 2x layer working set, defer prefetch
            if self.mode == "adaptive" and not self.headroom_telemetry.can_double_buffer:
                ws.transition_to(PrefetchState.DEFERRED)
                self.stats["deferred_prefetches"] += 1
                return None

            if ws.prefetch_state in (PrefetchState.STAGED, PrefetchState.RESIDENT, PrefetchState.CONSUMING):
                return None

            if layer_id in self._in_flight_layers:
                return self._in_flight_layers[layer_id]

            # 2. Budget gatekeeper: verify staging layer won't cause thrash in device cache
            dev_mgr = self.memory_manager.device
            if dev_mgr is not None and getattr(dev_mgr, "cache", None) is not None:
                cache = dev_mgr.cache
                used = getattr(cache, "_used", 0)
                cap = getattr(cache, "capacity_bytes", getattr(dev_mgr, "capacity_bytes", 0))
                if isinstance(used, (int, float)) and isinstance(cap, (int, float)) and used + ws.logical_bytes > cap:
                    buffers_dict = getattr(cache, "_buffers", {})
                    unpinned_bytes = sum(
                        getattr(b, "size_bytes", 0)
                        for b in buffers_dict.values()
                        if not getattr(b, "is_pinned", False) and not getattr(b, "is_in_flight", False)
                    ) if isinstance(buffers_dict, dict) else 0
                    if used + ws.logical_bytes - unpinned_bytes > cap:
                        ws.transition_to(PrefetchState.DEFERRED)
                        self.stats["deferred_prefetches"] += 1
                        return None

            slot = self._acquire_staging_slot(layer_id)
            ws.staging_slot = slot
            ws.transition_to(PrefetchState.REQUESTED)
            ws.inflight_bytes = ws.logical_bytes

            future: Future[dict[str, DeviceBuffer]] = Future()
            self._in_flight_layers[layer_id] = future
            self.stats["total_prefetches"] += 1

        self._executor.submit(self._async_stage_task, layer_id, future)
        return future

    def _async_stage_task(self, layer_id: int, future: Future[dict[str, DeviceBuffer]]) -> None:
        ws = self.working_sets[layer_id]
        try:
            ws.transition_to(PrefetchState.LOADING)
            buffers = self._stage_layer_weights(layer_id)
            ws.buffers = buffers
            ws.resident_bytes = sum(b.size_bytes for b in buffers.values())
            ws.inflight_bytes = 0
            ws.transition_to(PrefetchState.STAGED)

            with self._lock:
                self.stats["total_transfer_bytes"] += ws.resident_bytes
                self._in_flight_layers.pop(layer_id, None)

            future.set_result(buffers)
        except Exception as e:
            logger.error("Async staging for layer %d failed: %s", layer_id, e)
            with self._lock:
                ws.inflight_bytes = 0
                self._in_flight_layers.pop(layer_id, None)
                self._release_staging_slot(layer_id)
            future.set_exception(e)

    def _stage_layer_weights(self, layer_id: int) -> dict[str, DeviceBuffer]:
        """Fetch and stage all weights for layer_id into device memory."""
        ws = self.working_sets[layer_id]
        backend = self.memory_manager.device.backend if self.memory_manager.device else None
        buffers: dict[str, DeviceBuffer] = {}

        tensors = getattr(self.manifest, "tensors", [])
        tensor_meta_map = {t.name: t for t in tensors}
        for role, t_name in ws.tensor_names.items():
            if tensors and t_name not in tensor_meta_map and (
                self.memory_manager.packed_registry is None
                or not self.memory_manager.packed_registry.has(t_name)
            ):
                continue
            buf = self.memory_manager.get_device_buffer(t_name)
            meta = self.memory_manager._resolve_tensor(t_name)
            if backend is not None and hasattr(backend, "_mx"):
                import mlx.core as mx
                if not isinstance(buf.device_handle, mx.array) or buf.device_handle.shape != meta.shape:
                    raw_bytes = self.memory_manager.get(meta)
                    from llmrt.models.materializer import TensorMaterializer
                    mlx_arr = TensorMaterializer.to_mlx_array(meta, raw_bytes)
                    buf.device_handle = mlx_arr
                    buf.data = mlx_arr

                # If this tensor is pre-quantized (e.g. U32 with corresponding .scales and .biases)
                if meta.dtype.upper() in ("U32", "UINT32", "U8", "UINT8") and t_name.endswith(".weight"):
                    scales_name = t_name[:-7] + ".scales"
                    biases_name = t_name[:-7] + ".biases"
                    bias_name = t_name[:-7] + ".bias"
                    s_meta = tensor_meta_map.get(scales_name)
                    b_meta = tensor_meta_map.get(biases_name) or tensor_meta_map.get(bias_name)
                    if s_meta is not None and b_meta is not None and getattr(buf, "quant_weight", None) is None:
                        s_raw = self.memory_manager.get(s_meta)
                        s_arr = TensorMaterializer.to_mlx_array(s_meta, s_raw)
                        b_raw = self.memory_manager.get(b_meta)
                        b_arr = TensorMaterializer.to_mlx_array(b_meta, b_raw)
                        from llmrt.models.quantization import QuantizedWeight
                        w_handle = buf.device_handle
                        if hasattr(w_handle, "dtype") and w_handle.dtype == mx.uint8:
                            w_handle = w_handle.view(mx.uint32)
                        mx.eval(w_handle, s_arr, b_arr)
                        if hasattr(mx, "synchronize"):
                            mx.synchronize()
                        in_feat = s_arr.shape[-1] * 64
                        packed_bytes = meta.shape[-1] * (4 if "32" in meta.dtype.upper() else 1)
                        q_bits = int(round((packed_bytes * 8) / in_feat)) if in_feat > 0 else (4 if "32" in meta.dtype else 8)
                        qw = QuantizedWeight(
                            weight=w_handle,
                            scales=s_arr,
                            biases=b_arr,
                            group_size=64,
                            bits=q_bits,
                            shape=meta.shape,
                            nbytes=buf.size_bytes + s_meta.nbytes + b_meta.nbytes,
                        )
                        buf.is_quantized = True
                        buf.quant_weight = qw

                # M19: Quantize 2D projection weights on staging
                elif self.quantize_weights and len(meta.shape) >= 2 and not getattr(buf, "is_quantized", False):
                    from llmrt.models.quantization import quantize_array
                    qw = quantize_array(buf.device_handle, group_size=self.quant_group_size, bits=self.quant_bits)
                    buf.is_quantized = True
                    buf.quant_weight = qw
                    buf.device_handle = qw
                    old_size = buf.size_bytes
                    buf.size_bytes = qw.nbytes
                    dev_mgr = self.memory_manager.device
                    if dev_mgr is not None and getattr(dev_mgr, "cache", None) is not None:
                        cache = dev_mgr.cache
                        with cache._lock:
                            cache._used = max(0, cache._used - old_size + qw.nbytes)

            buffers[role] = buf

        if backend is not None and hasattr(backend, "_mx"):
            import mlx.core as mx
            eval_list = []
            for b in buffers.values():
                if hasattr(b, "quant_weight") and b.quant_weight is not None:
                    qw = b.quant_weight
                    eval_list.extend([qw.weight, qw.scales, qw.biases])
                if hasattr(b, "device_handle") and isinstance(b.device_handle, mx.array):
                    eval_list.append(b.device_handle)
            if eval_list:
                mx.eval(*eval_list)
                if hasattr(mx, "synchronize"):
                    mx.synchronize()

        return buffers

    def ensure_layer_resident(self, layer_id: int) -> tuple[dict[str, DeviceBuffer], float]:
        """Ensure layer weights are resident in device memory before compute begins.

        Waits for in-flight prefetch if necessary.
        Returns:
            (buffers, wait_time_ms)
        """
        ws = self.working_sets[layer_id]
        wait_ms = 0.0

        future = None
        with self._lock:
            future = self._in_flight_layers.get(layer_id)

        if future is not None:
            t0 = time.perf_counter()
            buffers = future.result()
            wait_ms = (time.perf_counter() - t0) * 1000.0
        elif ws.prefetch_state == PrefetchState.STAGED:
            buffers = ws.buffers
        else:
            # Demand load
            t0 = time.perf_counter()
            buffers = self._stage_layer_weights(layer_id)
            wait_ms = (time.perf_counter() - t0) * 1000.0
            ws.buffers = buffers
            ws.resident_bytes = sum(b.size_bytes for b in buffers.values())
            self.stats["reloads"] += 1

        ws.transition_to(PrefetchState.CONSUMING)
        ws.last_use = time.monotonic()
        return buffers, wait_ms

    def record_layer_execution(
        self,
        layer_id: int,
        compute_start: float,
        compute_end: float,
        wait_ms: float,
        resident_before: int,
        resident_after: int,
    ) -> LayerPipelineTrace:
        """Record fine-grained layer pipeline trace and analyze temporal overlap."""
        ws = self.working_sets[layer_id]
        ws.timestamps.compute_start = compute_start
        ws.timestamps.compute_end = compute_end
        ws.transition_to(PrefetchState.RELEASE_PENDING)

        pf_start = ws.timestamps.load_start or 0.0
        pf_end = ws.timestamps.load_complete or 0.0

        # Overlap criteria: Was prefetch completed before current layer compute finished?
        ready_before_compute_end = (pf_end > 0.0 and compute_end > 0.0 and pf_end <= compute_end)

        with self._lock:
            self.stats["total_prefetch_wait_ms"] += wait_ms
            if ws.timestamps.request_time is not None:
                self.stats["useful_prefetches"] += 1
                if wait_ms < 0.5:
                    self.stats["fully_hidden_prefetches"] += 1
                elif wait_ms < (compute_end - compute_start) * 1000.0:
                    self.stats["partially_hidden_prefetches"] += 1
                else:
                    self.stats["late_prefetches"] += 1

        trace = LayerPipelineTrace(
            layer_id=layer_id,
            weight_prefetch_start=pf_start,
            weight_prefetch_end=pf_end,
            compute_start=compute_start,
            compute_end=compute_end,
            prefetch_ready_before_compute_end=ready_before_compute_end,
            prefetch_wait_ms=wait_ms,
            resident_before_compute=resident_before,
            resident_after_compute=resident_after,
            eviction_time=0.0,
            inflight_bytes=ws.inflight_bytes,
            resident_bytes=ws.resident_bytes,
            staging_slot=ws.staging_slot,
        )
        self.traces.append(trace)
        return trace

    def release_layer(self, layer_id: int, evict: bool = False) -> None:
        """Mark layer complete, release its staging slot, and optionally evict if constrained."""
        if layer_id < 0 or layer_id >= self.num_layers:
            return

        ws = self.working_sets[layer_id]
        self._release_staging_slot(layer_id)

        if evict:
            dev_mgr = self.memory_manager.device
            if dev_mgr is not None:
                for t_name in ws.tensor_names.values():
                    # Unpin and evict
                    dev_mgr.unpin_buffer(t_name)
                    # Evict from device cache if present
                    with dev_mgr.cache._lock:
                        buf = dev_mgr.cache._buffers.pop(t_name, None)
                        if buf is not None:
                            buf.is_resident = False
                            dev_mgr.cache._used -= buf.size_bytes
                            dev_mgr.cache._evictions += 1
            ws.transition_to(PrefetchState.EVICTED)
            self.stats["evictions"] += 1
        else:
            ws.transition_to(PrefetchState.RESIDENT)

    def reset(self) -> None:
        """Reset state between generation sequences."""
        with self._lock:
            self._staging_slots = {"STAGING_A": None, "STAGING_B": None}
            self._in_flight_layers.clear()
            self.traces.clear()
            for ws in self.working_sets:
                ws.prefetch_state = PrefetchState.NOT_REQUESTED
                ws.staging_slot = None
                ws.buffers.clear()
                ws.resident_bytes = 0
                ws.inflight_bytes = 0
                ws.timestamps = ws.timestamps.__class__()
                ws.transition_history.clear()

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=False)

    def shutdown(self) -> None:
        self.close()
