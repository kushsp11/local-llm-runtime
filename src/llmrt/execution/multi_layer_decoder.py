"""M5 — Multi-Layer Decoder Execution.

Provides:
  MultiLayerDecoder             — full-sequence forward pass across N layers
  MultiLayerIncrementalDecoder  — per-token, per-layer KV-cached autoregressive execution

Both reuse existing M4B/M4C components:
  - DecoderLayer   (single-layer full-sequence forward)
  - IncrementalDecoder (single-layer incremental forward)
  - KVCache        (per-layer K/V accumulation)
  - MemoryManager  (RAM ↔ DeviceMemoryManager ↔ AppleSiliconDeviceBackend)
  - PrefetchEngine (optional layer-weight prefetch)
  - ExecutionGraph + TensorDependencyPlanner (graph-driven scheduling)

No new memory tiers are introduced.
KV tensors remain in MLX unified memory (M4C qualification preserved).
"""
from __future__ import annotations

import logging
import time
from typing import Any

from llmrt.device.buffer import DeviceBackend, DeviceBuffer
from llmrt.execution.decoder import DecoderLayer
from llmrt.execution.incremental import IncrementalDecoder, _rope_mlx
from llmrt.execution.kv_cache import KVCache, KVCacheError
from llmrt.execution.multi_layer import build_execution_plan, build_multi_layer_graph, layer_weight_names_for
from llmrt.execution.dependency_planner import TensorDependencyPlanner
from llmrt.memory.manager import MemoryManager
from llmrt.models.manifest import ModelManifest
from llmrt.execution.pipeline_scheduler import PipelineScheduler, LayerPipelineTrace

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MultiLayerDecoder — full-sequence reference pass
# ---------------------------------------------------------------------------

class MultiLayerDecoder:
    """Full-sequence multi-layer decoder forward pass.

    Executes DecoderLayer.forward() sequentially for each layer,
    passing the output of layer L as input to layer L+1.
    Uses the existing MemoryManager hierarchy for weight retrieval.

    This is the correctness oracle for MultiLayerIncrementalDecoder.
    """

    def __init__(
        self,
        num_layers: int,
        manifest: ModelManifest,
        memory_manager: MemoryManager,
        num_heads: int,
        head_dim: int,
        eps: float = 1e-5,
        theta: float = 10000.0,
        num_kv_heads: int | None = None,
        rope_traditional: bool | None = None,
    ) -> None:
        self.num_layers = num_layers
        self.manifest = manifest
        self.memory_manager = memory_manager
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = head_dim
        self.eps = eps
        self.theta = theta
        self.rope_traditional = rope_traditional

        # Build one DecoderLayer per layer index — all share the same MemoryManager
        self._layers: list[DecoderLayer] = [
            DecoderLayer(
                layer_idx=L,
                manifest=manifest,
                memory_manager=memory_manager,
                eps=eps,
                is_placeholder_attention=False,
                num_heads=num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=head_dim,
                theta=theta,
                rope_traditional=rope_traditional,
            )
            for L in range(num_layers)
        ]

        # Telemetry
        self.forward_calls: int = 0

    def forward(
        self,
        x_buf: DeviceBuffer,
        backend: DeviceBackend,
    ) -> tuple[DeviceBuffer, list[DeviceBuffer]]:
        """Execute full-sequence forward pass through all layers.

        Parameters
        ----------
        x_buf : DeviceBuffer
            Input hidden states, shape [T, hidden_dim].
        backend : DeviceBackend

        Returns
        -------
        (final_output_buf, layer_outputs)
            final_output_buf : DeviceBuffer [T, hidden_dim] — output of last layer
            layer_outputs    : list of DeviceBuffer, one per layer [T, hidden_dim]
        """
        current = x_buf
        layer_outputs: list[DeviceBuffer] = []

        for L, layer in enumerate(self._layers):
            current = layer.forward(current, backend)
            layer_outputs.append(current)

        self.forward_calls += 1
        return current, layer_outputs

    def reset_stats(self) -> None:
        self.forward_calls = 0


# ---------------------------------------------------------------------------
# MultiLayerIncrementalDecoder — incremental (one token at a time) multi-layer
# ---------------------------------------------------------------------------

class MultiLayerIncrementalDecoder:
    """Incremental multi-layer decoder: one token per step, per-layer KV caches.

    Architecture
    ------------
    For each token t:
        x[0] = input_t [1, hidden_dim]
        x[L+1] = IncrementalDecoder[L].step(x[L], backend)    for L in 0..N-1

    Each layer maintains its own KVCache[L] with independent K/V history.
    Weight retrieval uses the existing MemoryManager hierarchy.

    Prefetch integration
    --------------------
    If prefetch_engine is supplied (via MemoryManager.prefetch_engine or
    explicitly), the decoder calls mm.prefetch_for_device() after finishing
    each layer's attention block, submitting upcoming-layer weight candidates
    according to TensorDependencyPlanner.

    Telemetry
    ---------
    Per-layer counters are available through .layer_stats[L].
    """

    def __init__(
        self,
        num_layers: int,
        manifest: ModelManifest,
        memory_manager: MemoryManager,
        num_heads: int,
        head_dim: int,
        max_seq_len: int = 2048,
        eps: float = 1e-5,
        theta: float = 10000.0,
        enable_prefetch: bool = True,
        prefetch_lookahead: int = 2,
        num_kv_heads: int | None = None,
        rope_traditional: bool | None = None,
        kv_budget_bytes: int | None = None,
        block_size: int = 16,
        qkv_mode: str = "fused",
        execution_mode: str = "reference",
        quantize_weights: bool = False,
        quant_bits: int = 4,
        quant_group_size: int = 64,
        enable_attention_sink: bool = False,
        sink_tokens: int = 4,
        sliding_window_size: int | None = None,
        quantize_kv: bool = False,
        kv_quant_bits: int = 8,
        kv_quant_group_size: int = 32,
    ) -> None:
        self.num_layers = num_layers
        self.manifest = manifest
        self.memory_manager = memory_manager
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.eps = eps
        self.theta = theta
        self.enable_prefetch = enable_prefetch
        self.prefetch_lookahead = prefetch_lookahead
        self.rope_traditional = rope_traditional
        self.kv_budget_bytes = kv_budget_bytes
        self.block_size = block_size
        self.qkv_mode = qkv_mode
        self.execution_mode = execution_mode
        self.quantize_weights = quantize_weights
        self.quant_bits = quant_bits
        self.quant_group_size = quant_group_size
        self.enable_attention_sink = enable_attention_sink
        self.sink_tokens = sink_tokens
        self.sliding_window_size = sliding_window_size
        self.quantize_kv = quantize_kv
        self.kv_quant_bits = kv_quant_bits
        self.kv_quant_group_size = kv_quant_group_size

        from llmrt.execution.kv_manager import KVResidencyManager
        self.residency_manager: KVResidencyManager | None = (
            KVResidencyManager(kv_budget_bytes=kv_budget_bytes, block_size=block_size)
            if kv_budget_bytes is not None or block_size is not None
            else None
        )

        # One IncrementalDecoder per layer
        self._decoders: list[IncrementalDecoder] = []
        for L in range(num_layers):
            dec = IncrementalDecoder(
                layer_idx=L,
                manifest=manifest,
                memory_manager=memory_manager,
                num_heads=num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=head_dim,
                max_seq_len=max_seq_len,
                eps=eps,
                theta=theta,
                rope_traditional=rope_traditional,
                residency_manager=self.residency_manager,
                block_size=block_size,
                enable_attention_sink=enable_attention_sink,
                sink_tokens=sink_tokens,
                sliding_window_size=sliding_window_size,
                quantize_kv=self.quantize_kv,
                kv_quant_bits=self.kv_quant_bits,
                kv_quant_group_size=self.kv_quant_group_size,
            )
            dec.qkv_mode = qkv_mode
            dec.execution_mode = execution_mode
            self._decoders.append(dec)

        # Build execution graph + dependency planner for prefetch scheduling
        from llmrt.models.moe_mapping import MoETensorMapper, MoESchema
        self._moe_schema, self._moe_params = MoETensorMapper.detect_schema(manifest)
        self.is_moe = (self._moe_schema != MoESchema.DENSE)

        is_packed = memory_manager.packed_registry is not None and len(memory_manager.packed_registry.registered_names) > 0
        self._graph = build_multi_layer_graph(
            num_layers,
            head_dim * num_heads,
            packed_qkv=is_packed,
            is_moe=self.is_moe,
            moe_schema=self._moe_schema.value,
        )
        self._plan = build_execution_plan(self._graph)
        tensor_sizes = {
            t.name: t.nbytes for t in manifest.tensors
            if hasattr(t, "nbytes")
        } if hasattr(manifest.tensors[0], "nbytes") else {}
        if is_packed and memory_manager.packed_registry is not None:
            for p_name in memory_manager.packed_registry.registered_names:
                p_meta = memory_manager.packed_registry.get(p_name)
                if p_meta is not None:
                    tensor_sizes[p_name] = p_meta.nbytes

        self._dep_planner = TensorDependencyPlanner(
            plan=self._plan,
            max_lookahead_steps=prefetch_lookahead * 4,
            tensor_sizes=tensor_sizes,
        )

        # M17/M18/M19: Double-buffered layer pipeline scheduler with adaptive headroom & quantization awareness
        self.pipeline_scheduler: PipelineScheduler | None = (
            PipelineScheduler(
                num_layers=num_layers,
                manifest=manifest,
                memory_manager=memory_manager,
                lookahead=prefetch_lookahead if enable_prefetch else 0,
                mode=self.execution_mode,
                kv_budget_bytes=self.kv_budget_bytes or 0,
                quantize_weights=quantize_weights,
                quant_bits=quant_bits,
                quant_group_size=quant_group_size,
            )
            if self.execution_mode in ("pipelined", "adaptive")
            else None
        )

        # Counters
        self.step_count: int = 0
        self.total_device_ops: int = 0

    # ------------------------------------------------------------------
    # Per-layer convenience accessors
    # ------------------------------------------------------------------

    @property
    def layer_decoders(self) -> list[IncrementalDecoder]:
        return self._decoders

    @property
    def kv_caches(self) -> list[KVCache | None]:
        return [dec.kv_cache for dec in self._decoders]

    def layer_stats(self, layer_idx: int) -> dict[str, int]:
        dec = self._decoders[layer_idx]
        kvc = dec.kv_cache
        kv_b = 0
        if kvc is not None:
            if kvc.blocks:
                kv_b = sum(b.size_bytes for b in kvc.blocks)
            elif kvc._k is not None:
                kv_b = kvc._k.nbytes + kvc._v.nbytes

        return {
            "layer": layer_idx,
            "k_proj_calls": dec.k_proj_calls,
            "v_proj_calls": dec.v_proj_calls,
            "q_proj_calls": dec.q_proj_calls,
            "qkv_proj_calls": getattr(dec, "qkv_proj_calls", 0),
            "pin_events": dec.pin_events,
            "unpin_events": dec.unpin_events,
            "device_op_count": dec.device_op_count,
            "step_count": dec.step_count,
            "kv_seq_len": kvc.seq_len if kvc else 0,
            "kv_k_shape": list(kvc._k.shape) if (kvc and kvc._k is not None) else (
                [kvc.num_kv_heads, kvc.seq_len, kvc.head_dim] if (kvc and kvc.blocks) else []
            ),
            "kv_v_shape": list(kvc._v.shape) if (kvc and kvc._v is not None) else (
                [kvc.num_kv_heads, kvc.seq_len, kvc.head_dim] if (kvc and kvc.blocks) else []
            ),
            "kv_bytes": kv_b,
            "kv_resident_bytes": kvc.resident_bytes if kvc else 0,
            "kv_blocks_count": len(kvc.blocks) if kvc else 0,
        }

    def all_layer_stats(self) -> list[dict[str, int]]:
        return [self.layer_stats(L) for L in range(self.num_layers)]

    # ------------------------------------------------------------------
    # Core incremental step
    # ------------------------------------------------------------------

    def step(
        self,
        x_buf: DeviceBuffer,
        backend: DeviceBackend,
    ) -> tuple[DeviceBuffer, list[DeviceBuffer]]:
        """Execute one incremental decode step through all layers.

        Parameters
        ----------
        x_buf : DeviceBuffer
            Current token hidden state [1, hidden_dim].
        backend : DeviceBackend

        Returns
        -------
        (final_output, layer_outputs)
        """
        current = x_buf
        layer_outputs: list[DeviceBuffer] = []

        if self.execution_mode in ("pipelined", "adaptive") and self.pipeline_scheduler is not None:
            # M17/M18 Pipelined/Adaptive Scheduling Algorithm
            ps = self.pipeline_scheduler
            can_db = ps.headroom_telemetry.can_double_buffer

            for L, dec in enumerate(self._decoders):
                w_bufs, wait_ms = ps.ensure_layer_resident(L)

                # Initiate asynchronous prefetch of Layer L+1 while Layer L executes
                if L < self.num_layers - 1:
                    ps.prefetch_layer(L + 1)
                    if ps.lookahead > 1 and L < self.num_layers - 2:
                        ps.prefetch_layer(L + 2)

                # Async KV prefetch
                if self.residency_manager is not None and L < self.num_layers - 1:
                    try:
                        self.residency_manager.prefetch_layer(L + 1)
                    except Exception as kv_pf_err:
                        logger.debug("KV prefetch for layer %d failed: %s", L + 1, kv_pf_err)

                dev_mgr = self.memory_manager.device
                res_before = dev_mgr.cache.used_bytes if dev_mgr else 0

                t0_comp = time.perf_counter()
                out = dec.step(current, backend, weight_buffers=w_bufs)
                t1_comp = time.perf_counter()

                res_after = dev_mgr.cache.used_bytes if dev_mgr else 0

                # Record execution trace
                ps.record_layer_execution(
                    layer_id=L,
                    compute_start=t0_comp,
                    compute_end=t1_comp,
                    wait_ms=wait_ms,
                    resident_before=res_before,
                    resident_after=res_after,
                )

                if self.residency_manager is not None:
                    self.residency_manager.record_compute_event(L, t0_comp, t1_comp)

                # Memory management:
                # When headroom < 2x layer working set, release layer L immediately to avoid next-layer load contention
                if not can_db:
                    ps.release_layer(L, evict=True)
                elif dev_mgr and dev_mgr.capacity_bytes < (self.manifest.config.num_hidden_layers if self.manifest.config else 28) * 200 * 1024 * 1024:
                    if L > 0:
                        ps.release_layer(L - 1, evict=True)
                else:
                    if L > 0:
                        ps.release_layer(L - 1, evict=False)

                layer_outputs.append(out)
                current = out

            # Release final layer if double buffering was active
            if can_db:
                ps.release_layer(self.num_layers - 1, evict=False)

        else:
            for L, dec in enumerate(self._decoders):
                # 1. Trigger weight prefetch for upcoming layer
                if self.enable_prefetch and L < self.num_layers - 1:
                    current_node = f"layer_{L}_attn"
                    if self.memory_manager.device is not None:
                        try:
                            self.memory_manager.prefetch_for_device(
                                current_node_or_step=current_node,
                                dependency_planner=self._dep_planner,
                                lookahead=self.prefetch_lookahead,
                            )
                        except Exception as pf_err:
                            logger.debug("Weight prefetch for layer %d failed: %s", L, pf_err)

                # 2. Asynchronous KV double-buffering prefetch:
                # While layer L is being computed, pipeline async reload for layer L+1 KV pages
                if self.residency_manager is not None and L < self.num_layers - 1:
                    try:
                        self.residency_manager.prefetch_layer(L + 1)
                    except Exception as kv_pf_err:
                        logger.debug("KV prefetch for layer %d failed: %s", L + 1, kv_pf_err)

                t0_comp = time.perf_counter()
                out = dec.step(current, backend)
                t1_comp = time.perf_counter()

                if self.residency_manager is not None:
                    self.residency_manager.record_compute_event(L, t0_comp, t1_comp)

                layer_outputs.append(out)
                current = out

        self.step_count += 1
        self.total_device_ops = sum(d.device_op_count for d in self._decoders)

        return current, layer_outputs

    # ------------------------------------------------------------------
    # Batched chunk prefill step (M9)
    # ------------------------------------------------------------------

    def forward_chunk(
        self,
        x_buf: DeviceBuffer,
        backend: DeviceBackend,
    ) -> tuple[DeviceBuffer, list[DeviceBuffer]]:
        """Execute forward pass for a chunk of tokens across all layers.

        Parameters
        ----------
        x_buf : DeviceBuffer
            Chunk of token hidden states [chunk_len, hidden_dim].
        backend : DeviceBackend

        Returns
        -------
        (final_output, layer_outputs)
        """
        current = x_buf
        layer_outputs: list[DeviceBuffer] = []

        if self.execution_mode in ("pipelined", "adaptive") and self.pipeline_scheduler is not None:
            ps = self.pipeline_scheduler
            can_db = ps.headroom_telemetry.can_double_buffer

            for L, dec in enumerate(self._decoders):
                w_bufs, wait_ms = ps.ensure_layer_resident(L)

                if L < self.num_layers - 1:
                    ps.prefetch_layer(L + 1)
                    if ps.lookahead > 1 and L < self.num_layers - 2:
                        ps.prefetch_layer(L + 2)

                if self.residency_manager is not None and L < self.num_layers - 1:
                    try:
                        self.residency_manager.prefetch_layer(L + 1)
                    except Exception as kv_pf_err:
                        logger.debug("KV prefetch for chunk layer %d failed: %s", L + 1, kv_pf_err)

                dev_mgr = self.memory_manager.device
                res_before = dev_mgr.cache.used_bytes if dev_mgr else 0

                t0_comp = time.perf_counter()
                out = dec.forward_chunk(current, backend, weight_buffers=w_bufs)
                t1_comp = time.perf_counter()

                res_after = dev_mgr.cache.used_bytes if dev_mgr else 0

                ps.record_layer_execution(
                    layer_id=L,
                    compute_start=t0_comp,
                    compute_end=t1_comp,
                    wait_ms=wait_ms,
                    resident_before=res_before,
                    resident_after=res_after,
                )

                if self.residency_manager is not None:
                    self.residency_manager.record_compute_event(L, t0_comp, t1_comp)

                if not can_db:
                    ps.release_layer(L, evict=True)
                elif dev_mgr and dev_mgr.capacity_bytes < (self.manifest.config.num_hidden_layers if self.manifest.config else 28) * 200 * 1024 * 1024:
                    if L > 0:
                        ps.release_layer(L - 1, evict=True)
                else:
                    if L > 0:
                        ps.release_layer(L - 1, evict=False)

                layer_outputs.append(out)
                current = out

            if can_db:
                ps.release_layer(self.num_layers - 1, evict=False)

        else:
            for L, dec in enumerate(self._decoders):
                if self.enable_prefetch and L < self.num_layers - 1:
                    current_node = f"layer_{L}_attn"
                    if self.memory_manager.device is not None:
                        try:
                            self.memory_manager.prefetch_for_device(
                                current_node_or_step=current_node,
                                dependency_planner=self._dep_planner,
                                lookahead=self.prefetch_lookahead,
                            )
                        except Exception as pf_err:
                            logger.debug("Prefetch for layer %d failed: %s", L, pf_err)

                if self.residency_manager is not None and L < self.num_layers - 1:
                    try:
                        self.residency_manager.prefetch_layer(L + 1)
                    except Exception as kv_pf_err:
                        logger.debug("KV prefetch for chunk layer %d failed: %s", L + 1, kv_pf_err)

                t0_comp = time.perf_counter()
                out = dec.forward_chunk(current, backend)
                t1_comp = time.perf_counter()

                if self.residency_manager is not None:
                    self.residency_manager.record_compute_event(L, t0_comp, t1_comp)

                layer_outputs.append(out)
                current = out

        chunk_len = x_buf.device_handle.shape[0] if hasattr(x_buf.device_handle, "shape") else 1
        self.step_count += chunk_len
        self.total_device_ops = sum(d.device_op_count for d in self._decoders)

        return current, layer_outputs

    # ------------------------------------------------------------------
    # Reset for new generation sequence
    # ------------------------------------------------------------------

    def truncate(self, target_len: int) -> None:
        """Truncate KV caches across all layer decoders to target_len.

        Parameters
        ----------
        target_len : int
            Target sequence length to preserve.
        """
        for dec in self._decoders:
            if hasattr(dec, "kv_cache") and dec.kv_cache is not None:
                dec.kv_cache.truncate(target_len)
            if hasattr(dec, "step_count"):
                dec.step_count = target_len
        self.step_count = target_len

    def reset(self) -> None:
        """Reset all per-layer KV caches and counters for a new sequence."""
        for dec in self._decoders:
            dec.reset()
        if self.residency_manager is not None:
            self.residency_manager.reset()
        if self.pipeline_scheduler is not None:
            self.pipeline_scheduler.reset()
        self.step_count = 0
        self.total_device_ops = 0

    # ------------------------------------------------------------------
    # Aggregate telemetry
    # ------------------------------------------------------------------

    @property
    def total_k_proj_calls(self) -> int:
        return sum(d.k_proj_calls for d in self._decoders)

    @property
    def total_v_proj_calls(self) -> int:
        return sum(d.v_proj_calls for d in self._decoders)

    @property
    def total_kv_bytes(self) -> int:
        if self.residency_manager is not None:
            return self.residency_manager.allocated_bytes
        total = 0
        for dec in self._decoders:
            kvc = dec.kv_cache
            if kvc and kvc._k is not None:
                total += kvc._k.nbytes + kvc._v.nbytes
        return total

    @property
    def kv_stats(self) -> dict[str, Any]:
        if self.residency_manager is not None:
            return self.residency_manager.stats()
        return {
            "kv_budget_bytes": None,
            "kv_allocated_bytes": self.total_kv_bytes,
            "kv_resident_bytes": self.total_kv_bytes,
            "kv_peak_bytes": self.total_kv_bytes,
            "kv_evicted_bytes": 0,
            "kv_reloaded_bytes": 0,
            "kv_eviction_events": 0,
            "kv_reload_events": 0,
            "kv_blocks_count": 0,
            "kv_tokens_cached": sum(d.kv_cache.seq_len for d in self._decoders if d.kv_cache),
        }

    @property
    def cpu_fallback_count(self) -> int:
        return sum(d.cpu_fallback_count for d in self._decoders)

    @property
    def total_cpu_fallbacks(self) -> int:
        return self.cpu_fallback_count

