"""M4C — Incremental (one-token-at-a-time) decoder layer execution.

Wraps the M4B DecoderLayer and AttentionOperator to provide stateful,
KV-cached, autoregressive single-token execution on Apple Silicon (MLX).

Architecture
------------
    IncrementalDecoder
        ↓ per step
    DecoderLayer (reuses M4B weight staging / memory hierarchy)
        ↓
    IncrementalAttentionOperator
        ├── apply RoPE at absolute position pos_id
        ├── append new K, V to KVCache
        ├── retrieve full K_cache, V_cache from KVCache
        ├── compute scaled dot-product attention over full history
        └── return context for current token only

Correctness guarantee
---------------------
For a sequence of length T executed one token at a time, the final hidden
state of token T produced by IncrementalDecoder must be numerically
equivalent (atol ≤ 1.5e-2) to the same token's output from a single
full-sequence forward pass through DecoderLayer with real M4B attention.

Constraints (preserved from M0–M4B)
-------------------------------------
- No CPU fallback during device execution.
- Weight retrieval goes through MemoryManager hierarchy.
- Pinning/eviction safety is identical to M4B.
- No new memory tiers introduced.
- Compatible with SimulatedDeviceBackend for CPU-only test runs.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any

from llmrt.device.buffer import DeviceBackend, DeviceBuffer, DeviceMemoryError
from llmrt.execution.kv_cache import KVCache, KVCacheError
from llmrt.execution.operators import OperatorError
from llmrt.memory.manager import MemoryManager
from llmrt.models.manifest import ModelManifest
from llmrt.models.materializer import TensorMaterializer

logger = logging.getLogger(__name__)


class IncrementalAttentionError(RuntimeError):
    """Raised when incremental attention encounters a correctness-breaking condition."""
    pass


def _rope_mlx(
    x: Any,
    offset: int,
    theta: float = 10000.0,
    traditional: bool = True,
    rope_freqs: Any | None = None,
) -> Any:
    """Apply RoPE to x: [num_heads, seq_len, head_dim] at absolute positions starting at `offset`."""
    import mlx.core as mx
    H, S, D = x.shape
    if rope_freqs is not None:
        try:
            out = mx.fast.rope(x, D, traditional=traditional, base=None, scale=1.0, offset=offset, freqs=rope_freqs)
            mx.eval(out)
            return out
        except RuntimeError as e:
            if "Stream" in str(e):
                # Ensure freqs is evaluated in current thread stream
                mx.eval(rope_freqs)
                out = mx.fast.rope(x, D, traditional=traditional, base=None, scale=1.0, offset=offset, freqs=rope_freqs)
                mx.eval(out)
                return out
            raise
    else:
        out = mx.fast.rope(x, D, traditional=traditional, base=theta, scale=1.0, offset=offset)
        mx.eval(out)
        return out


def _rope_cpu(x: list, offset: int, theta: float = 10000.0) -> list:
    """CPU-reference RoPE for testing.  x: [H, S, D] nested list."""
    H = len(x)
    S = len(x[0])
    D = len(x[0][0])
    out = [[[0.0] * D for _ in range(S)] for _ in range(H)]
    for h in range(H):
        for pos_idx in range(S):
            pos = offset + pos_idx
            for i in range(0, D, 2):
                freq = 1.0 / (theta ** (2.0 * (i // 2) / D))
                angle = pos * freq
                c, s = math.cos(angle), math.sin(angle)
                x0 = x[h][pos_idx][i]
                x1 = x[h][pos_idx][i + 1]
                out[h][pos_idx][i]     = x0 * c - x1 * s
                out[h][pos_idx][i + 1] = x0 * s + x1 * c
    return out


class IncrementalDecoder:
    """Stateful single-layer incremental decoder using KV cache.

    Executes one token per step.  Internal KVCache grows by 1 token per call
    to `step()`.  Weights are retrieved from MemoryManager on every call,
    exactly as in the full-sequence DecoderLayer (M4B).

    Parameters
    ----------
    layer_idx : int
    manifest : ModelManifest
    memory_manager : MemoryManager
    eps : float
    num_heads : int
    num_kv_heads : int
    head_dim : int
    theta : float
    max_seq_len : int
        Maximum KV cache sequence length (hard budget).
    rope_traditional : bool
        Whether to rotate consecutive elements (True) or split halves (False).
    """

    def __init__(
        self,
        layer_idx: int,
        manifest: ModelManifest,
        memory_manager: MemoryManager,
        eps: float = 1e-5,
        num_heads: int | None = None,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        theta: float = 10000.0,
        max_seq_len: int = 2048,
        rope_traditional: bool | None = None,
        residency_manager: Any | None = None,
        block_size: int = 16,
        enable_attention_sink: bool = False,
        sink_tokens: int = 4,
        sliding_window_size: int | None = None,
        quantize_kv: bool = False,
        kv_quant_bits: int = 8,
        kv_quant_group_size: int = 32,
    ) -> None:
        self.layer_idx = layer_idx
        self.manifest = manifest
        self.memory_manager = memory_manager
        self.eps = eps
        self.theta = theta
        self.max_seq_len = max_seq_len
        self.residency_manager = residency_manager
        self.block_size = block_size
        self.enable_attention_sink = enable_attention_sink
        self.sink_tokens = sink_tokens
        self.sliding_window_size = sliding_window_size
        self.quantize_kv = quantize_kv
        self.kv_quant_bits = kv_quant_bits
        self.kv_quant_group_size = kv_quant_group_size

        cfg = manifest.config
        cfg_heads = getattr(cfg, "num_attention_heads", None) if cfg else None
        cfg_kv_heads = getattr(cfg, "num_key_value_heads", None) if cfg else None
        cfg_traditional = getattr(cfg, "rope_traditional", None) if cfg else None

        self.num_heads = num_heads or cfg_heads or 1
        self.num_kv_heads = num_kv_heads or cfg_kv_heads or self.num_heads
        self.rope_traditional = (
            rope_traditional if rope_traditional is not None
            else (cfg_traditional if cfg_traditional is not None else True)
        )

        cfg_hidden = getattr(cfg, "hidden_size", None) if cfg else None
        if head_dim is not None:
            self.head_dim = head_dim
        elif cfg_hidden is not None:
            if cfg_hidden % self.num_heads != 0:
                raise OperatorError(
                    f"hidden_size ({cfg_hidden}) is not divisible by num_heads ({self.num_heads})"
                )
            self.head_dim = cfg_hidden // self.num_heads
        else:
            self.head_dim = None  # inferred from weight shape at runtime

        self.rope_scaling = getattr(cfg, "rope_scaling", None) if cfg else None
        from llmrt.execution.segment import compute_llama_rope_freqs
        self.rope_freqs = compute_llama_rope_freqs(self.head_dim, self.theta, self.rope_scaling) if self.head_dim else None

        # Build tensor lookup map
        self.tensor_meta = {t.name: t for t in manifest.tensors}

        # Check for selective RoPE disabling (e.g. Flint full-attention layers)
        no_rope_layers = getattr(cfg, "no_rope_layer_indices", None) or []
        self.no_rope = self.layer_idx in no_rope_layers

        # Check for learned attention sink logit (e.g. Flint softmax_offset)
        sink_key_1 = f"model.layers.{self.layer_idx}.self_attn.softmax_offset"
        sink_key_2 = f"language_model.model.layers.{self.layer_idx}.self_attn.softmax_offset"
        self.has_softmax_offset = (sink_key_1 in self.tensor_meta or sink_key_2 in self.tensor_meta)

        # KV Cache
        self.kv_cache: KVCache | None = None  # initialised on first step

        # Telemetry
        self.device_op_count: int = 0
        self.step_count: int = 0
        self.q_proj_calls: int = 0
        self.k_proj_calls: int = 0
        self.v_proj_calls: int = 0
        self.qkv_proj_calls: int = 0
        self.pin_events: int = 0
        self.unpin_events: int = 0
        self.cpu_fallback_count: int = 0
        self.qkv_mode: str = "fused"  # 'fused', 'packed', or 'unfused'
        self.execution_mode: str = "reference"  # 'reference' or 'segmented'
        self.segment: Any | None = None

        # MoE Architecture binding (M23)
        from llmrt.models.moe_mapping import MoETensorMapper, MoESchema
        from llmrt.models.moe import MoEConfig, SparseMoEBlock, ExpertSlice
        from llmrt.execution.moe_scheduler import MoEExpertCache

        self._moe_schema, self._moe_params = MoETensorMapper.detect_schema(manifest)
        pfx_layer = f"model.layers.{self.layer_idx}."
        lpfx_layer = f"language_model.model.layers.{self.layer_idx}."
        layer_has_moe = any(
            (k.startswith(pfx_layer) or k.startswith(lpfx_layer))
            and any(m in k for m in ("switch_mlp", "experts", "block_sparse_moe", "mlp.gate.weight", "mlp.router.weight"))
            for k in self.tensor_meta
        )
        layer_has_dense_mlp = any(
            (k.startswith(pfx_layer) or k.startswith(lpfx_layer))
            and "mlp.gate_proj.weight" in k
            for k in self.tensor_meta
        )
        if layer_has_moe:
            self.is_moe = True
        elif layer_has_dense_mlp:
            self.is_moe = False
        else:
            self.is_moe = (self._moe_schema != MoESchema.DENSE)

        if self.is_moe:
            cfg = manifest.config
            num_experts = self._moe_params["num_experts"]
            top_k = self._moe_params["top_k"]
            hidden_dim = (self.head_dim * self.num_heads) if self.head_dim else 64
            intermediate_dim = getattr(cfg, "moe_intermediate_size", 0) or getattr(cfg, "intermediate_size", 128) if cfg else 128
            scoring_func = (
                getattr(cfg, "scoring_func", None)
                or getattr(cfg, "router_score_function", None)
                or "softmax"
            )
            norm_topk_prob = getattr(cfg, "norm_topk_prob", True)
            self.moe_config = MoEConfig(
                hidden_dim=hidden_dim,
                intermediate_dim=intermediate_dim,
                num_experts=num_experts,
                top_k=top_k,
                scoring_func=scoring_func,
                norm_topk_prob=norm_topk_prob,
            )
            self.moe_block = SparseMoEBlock(self.moe_config)

            def _load_expert_slice(l_idx: int, e_idx: int) -> ExpertSlice:
                import mlx.core as mx
                # Check for 3D stacked switch_mlp / experts tensors first
                gate_3d_cands = [
                    f"model.layers.{l_idx}.mlp.switch_mlp.gate_proj.weight",
                    f"model.layers.{l_idx}.mlp.experts.gate_proj.weight",
                    f"language_model.model.layers.{l_idx}.mlp.switch_mlp.gate_proj.weight",
                    f"language_model.model.layers.{l_idx}.mlp.experts.gate_proj.weight",
                ]
                gate_3d_name = next((c for c in gate_3d_cands if c in self.tensor_meta), None)
                if gate_3d_name is not None:
                    pfx = gate_3d_name.replace(".gate_proj.weight", "")
                    g_buf_3d = self._get_weight_buffer(f"{pfx}.gate_proj.weight")
                    u_buf_3d = self._get_weight_buffer(f"{pfx}.up_proj.weight")
                    d_buf_3d = self._get_weight_buffer(f"{pfx}.down_proj.weight")

                    # Slice expert e_idx
                    gw_h = g_buf_3d.device_handle
                    uw_h = u_buf_3d.device_handle
                    dw_h = d_buf_3d.device_handle

                    g_qw = getattr(g_buf_3d, "quant_weight", None)
                    u_qw = getattr(u_buf_3d, "quant_weight", None)
                    d_qw = getattr(d_buf_3d, "quant_weight", None)

                    from llmrt.models.quantization import QuantizedWeight
                    eval_arrays = []
                    if g_qw is not None:
                        w_slice = gw_h[e_idx]
                        if hasattr(w_slice, "dtype") and w_slice.dtype == mx.uint8:
                            w_slice = w_slice.view(mx.uint32)
                        s_slice = g_qw.scales[e_idx]
                        b_slice = g_qw.biases[e_idx] if g_qw.biases is not None else None
                        add_b = g_qw.additive_bias[e_idx] if getattr(g_qw, "additive_bias", None) is not None else None
                        eval_arrays.extend([w_slice, s_slice])
                        if b_slice is not None:
                            eval_arrays.append(b_slice)
                        if add_b is not None:
                            eval_arrays.append(add_b)
                        e_gw = QuantizedWeight(
                            weight=w_slice,
                            scales=s_slice,
                            biases=b_slice,
                            group_size=g_qw.group_size,
                            bits=g_qw.bits,
                            mode=getattr(g_qw, "mode", "affine"),
                            additive_bias=add_b,
                        )
                    else:
                        e_gw = gw_h[e_idx]
                        eval_arrays.append(e_gw)

                    if u_qw is not None:
                        w_slice = uw_h[e_idx]
                        if hasattr(w_slice, "dtype") and w_slice.dtype == mx.uint8:
                            w_slice = w_slice.view(mx.uint32)
                        s_slice = u_qw.scales[e_idx]
                        b_slice = u_qw.biases[e_idx] if u_qw.biases is not None else None
                        add_b = u_qw.additive_bias[e_idx] if getattr(u_qw, "additive_bias", None) is not None else None
                        eval_arrays.extend([w_slice, s_slice])
                        if b_slice is not None:
                            eval_arrays.append(b_slice)
                        if add_b is not None:
                            eval_arrays.append(add_b)
                        e_uw = QuantizedWeight(
                            weight=w_slice,
                            scales=s_slice,
                            biases=b_slice,
                            group_size=u_qw.group_size,
                            bits=u_qw.bits,
                            mode=getattr(u_qw, "mode", "affine"),
                            additive_bias=add_b,
                        )
                    else:
                        e_uw = uw_h[e_idx]
                        eval_arrays.append(e_uw)

                    if d_qw is not None:
                        w_slice = dw_h[e_idx]
                        if hasattr(w_slice, "dtype") and w_slice.dtype == mx.uint8:
                            w_slice = w_slice.view(mx.uint32)
                        s_slice = d_qw.scales[e_idx]
                        b_slice = d_qw.biases[e_idx] if d_qw.biases is not None else None
                        add_b = d_qw.additive_bias[e_idx] if getattr(d_qw, "additive_bias", None) is not None else None
                        eval_arrays.extend([w_slice, s_slice])
                        if b_slice is not None:
                            eval_arrays.append(b_slice)
                        if add_b is not None:
                            eval_arrays.append(add_b)
                        e_dw = QuantizedWeight(
                            weight=w_slice,
                            scales=s_slice,
                            biases=b_slice,
                            group_size=d_qw.group_size,
                            bits=d_qw.bits,
                            mode=getattr(d_qw, "mode", "affine"),
                            additive_bias=add_b,
                        )
                    else:
                        e_dw = dw_h[e_idx]
                        eval_arrays.append(e_dw)

                    return ExpertSlice(
                        expert_idx=e_idx,
                        gate_proj=e_gw,
                        up_proj=e_uw,
                        down_proj=e_dw,
                        nbytes=(gw_h[e_idx].nbytes + uw_h[e_idx].nbytes + dw_h[e_idx].nbytes),
                    )

                g_name, u_name, d_name = MoETensorMapper.resolve_expert_names(
                    self._moe_schema, l_idx, e_idx, self.manifest
                )
                g_buf = self._get_weight_buffer(g_name)
                u_buf = self._get_weight_buffer(u_name)
                d_buf = self._get_weight_buffer(d_name)
                nbytes = getattr(g_buf, "size_bytes", 0) + getattr(u_buf, "size_bytes", 0) + getattr(d_buf, "size_bytes", 0)
                return ExpertSlice(
                    expert_idx=e_idx,
                    gate_proj=g_buf,
                    up_proj=u_buf,
                    down_proj=d_buf,
                    nbytes=nbytes,
                )

            slice_bytes = max(1, 3 * hidden_dim * intermediate_dim * 2)
            # Retain all expert slices in cache to avoid re-slicing and cache thrashing across tokens
            cache_capacity = max(1024 * 1024 * 1024, slice_bytes * num_experts * 2)
            self.expert_cache = MoEExpertCache(
                capacity_bytes=cache_capacity,
                config=self.moe_config,
                loader_fn=_load_expert_slice,
            )

    # ------------------------------------------------------------------
    # Weight helpers (mirror of DecoderLayer._get_weight_buffer)
    # ------------------------------------------------------------------

    def _get_weight_buffer(self, sub_name: str) -> DeviceBuffer:
        if sub_name in self.tensor_meta:
            tensor_name = sub_name
        elif sub_name.startswith("model.layers.") or sub_name.startswith("language_model."):
            tensor_name = sub_name
        else:
            candidates = [
                f"model.layers.{self.layer_idx}.{sub_name}",
                f"language_model.model.layers.{self.layer_idx}.{sub_name}",
            ]
            tensor_name = next((c for c in candidates if c in self.tensor_meta), candidates[0])

        meta = self.tensor_meta.get(tensor_name)
        if meta is None and self.memory_manager.packed_registry is not None:
            packed_meta = self.memory_manager.packed_registry.get(tensor_name)
            if packed_meta is not None:
                meta = packed_meta.to_tensor_metadata()

        if meta is None:
            # Check alternative prefix fallback candidates
            for cand in (
                f"model.layers.{self.layer_idx}.{sub_name}",
                f"language_model.model.layers.{self.layer_idx}.{sub_name}",
            ):
                if cand in self.tensor_meta:
                    tensor_name = cand
                    meta = self.tensor_meta.get(tensor_name)
                    break

        if meta is None:
            raise OperatorError(f"Weight tensor '{tensor_name}' not found in manifest")

        buf = self.memory_manager.get_device_buffer(tensor_name)

        backend = self.memory_manager.device.backend if self.memory_manager.device else None
        if hasattr(backend, "_mx") and backend is not None:
            import mlx.core as mx
            if not isinstance(buf.device_handle, mx.array) or buf.device_handle.shape != meta.shape:
                raw_bytes = self.memory_manager.get(meta)
                mlx_arr = TensorMaterializer.to_mlx_array(meta, raw_bytes)
                buf.device_handle = mlx_arr
                buf.data = mlx_arr

            # Attach pre-quantized weight if scales exist
            if meta.dtype.upper() in ("U32", "UINT32", "U8", "UINT8") and tensor_name.endswith(".weight"):
                scales_name = tensor_name[:-7] + ".scales"
                biases_name = tensor_name[:-7] + ".biases"
                bias_name = tensor_name[:-7] + ".bias"
                s_meta = self.tensor_meta.get(scales_name)
                b_meta = self.tensor_meta.get(biases_name)
                add_bias_meta = self.tensor_meta.get(bias_name)
                if b_meta is None and add_bias_meta is not None:
                    if s_meta is not None and add_bias_meta.shape == s_meta.shape:
                        b_meta = add_bias_meta
                        add_bias_meta = None

                if s_meta is not None and getattr(buf, "quant_weight", None) is None:
                    s_raw = self.memory_manager.get(s_meta)
                    s_arr = TensorMaterializer.to_mlx_array(s_meta, s_raw)
                    b_arr = None
                    if b_meta is not None:
                        b_raw = self.memory_manager.get(b_meta)
                        b_arr = TensorMaterializer.to_mlx_array(b_meta, b_raw)
                    add_bias_arr = None
                    if add_bias_meta is not None:
                        add_raw = self.memory_manager.get(add_bias_meta)
                        add_bias_arr = TensorMaterializer.to_mlx_array(add_bias_meta, add_raw)

                    from llmrt.models.quantization import QuantizedWeight, resolve_quantization_meta
                    w_handle = buf.device_handle
                    if hasattr(w_handle, "dtype") and w_handle.dtype == mx.uint8:
                        w_handle = w_handle.view(mx.uint32)

                    eval_arrs = [w_handle, s_arr]
                    if b_arr is not None:
                        eval_arrs.append(b_arr)
                    if add_bias_arr is not None:
                        eval_arrs.append(add_bias_arr)
                    mx.eval(*eval_arrs)
                    if hasattr(mx, "synchronize"):
                        mx.synchronize()

                    q_group_size, q_bits, q_mode = resolve_quantization_meta(
                        tensor_name=tensor_name,
                        meta_shape=meta.shape,
                        meta_dtype=meta.dtype,
                        scales_shape=s_meta.shape,
                        manifest_config=self.manifest.config if self.manifest else None,
                    )
                    qw = QuantizedWeight(
                        weight=w_handle,
                        scales=s_arr,
                        biases=b_arr,
                        group_size=q_group_size,
                        bits=q_bits,
                        shape=meta.shape,
                        nbytes=buf.size_bytes + s_meta.nbytes + (b_meta.nbytes if b_meta else 0),
                        mode=q_mode,
                        additive_bias=add_bias_arr,
                    )
                    buf.is_quantized = True
                    buf.quant_weight = qw
        return buf

    # ------------------------------------------------------------------
    # Core incremental step
    # ------------------------------------------------------------------

    def step(
        self,
        x_buf: DeviceBuffer,
        backend: DeviceBackend,
        weight_buffers: dict[str, DeviceBuffer] | None = None,
    ) -> DeviceBuffer:
        """Execute one incremental decode step for the current token.

        Parameters
        ----------
        x_buf : DeviceBuffer
            Input hidden state for the *current* token only:
            shape [1, hidden_dim] (one token, not a full sequence).
        backend : DeviceBackend
            Active device backend.
        weight_buffers : dict[str, DeviceBuffer] | None
            Pre-staged/pipelined weight buffers for this layer.

        Returns
        -------
        DeviceBuffer
            Output hidden state for the current token: [1, hidden_dim].
        """
        pfx = f"layer_{self.layer_idx}"
        dev_mgr = self.memory_manager.device

        # Initialise KV cache on first step
        if self.kv_cache is None:
            if self.head_dim is None:
                # Infer from q_proj weight: [hidden_dim, hidden_dim] → head_dim = hidden_dim // num_heads
                q_cands = [
                    f"model.layers.{self.layer_idx}.self_attn.q_proj.weight",
                    f"language_model.model.layers.{self.layer_idx}.self_attn.q_proj.weight",
                ]
                q_meta = next((self.tensor_meta.get(c) for c in q_cands if c in self.tensor_meta), None)
                if q_meta is not None and len(q_meta.shape) == 2:
                    hidden_dim = q_meta.shape[1]
                    self.head_dim = hidden_dim // self.num_heads
                    if self.rope_freqs is None and self.rope_scaling:
                        from llmrt.execution.segment import compute_llama_rope_freqs
                        self.rope_freqs = compute_llama_rope_freqs(self.head_dim, self.theta, self.rope_scaling)
                else:
                    raise OperatorError("Cannot infer head_dim: q_proj weight not found or wrong shape")
            self.kv_cache = KVCache(
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                num_kv_heads=self.num_kv_heads,
                layer_idx=self.layer_idx,
                residency_manager=self.residency_manager,
                block_size=self.block_size,
                enable_attention_sink=self.enable_attention_sink,
                sink_tokens=self.sink_tokens,
                sliding_window_size=self.sliding_window_size,
                quantize_kv=self.quantize_kv,
                kv_quant_bits=self.kv_quant_bits,
                kv_quant_group_size=self.kv_quant_group_size,
            )

        current_pos = self.kv_cache.seq_len  # absolute position of the new token

        # Detect backend type
        use_mlx = hasattr(backend, "_mx")

        # Pin input
        if dev_mgr is not None and dev_mgr.is_resident(x_buf.tensor_name):
            dev_mgr.pin_buffer(x_buf.tensor_name)

        try:
            # -----------------------------------------------------------------
            # 1 & 2. RMSNorm + QKV Projection (Fused / Packed / Unfused)
            # -----------------------------------------------------------------
            has_packed = (
                self.memory_manager.packed_registry is not None
                and (
                    self.memory_manager.packed_registry.has(f"model.layers.{self.layer_idx}.self_attn.qkv_proj.weight")
                    or self.memory_manager.packed_registry.has(f"language_model.model.layers.{self.layer_idx}.self_attn.qkv_proj.weight")
                )
            )

            # M16 & M17: Fast-path execution segment for decode step
            if self.execution_mode in ("segmented", "pipelined") and use_mlx and has_packed and not self.is_moe:
                if self.segment is None:
                    from llmrt.execution.segment import ExecutionSegment
                    self.segment = ExecutionSegment(
                        layer_id=self.layer_idx,
                        num_heads=self.num_heads,
                        num_kv_heads=self.num_kv_heads,
                        head_dim=self.head_dim,
                        eps=self.eps,
                        theta=self.theta,
                        traditional_rope=self.rope_traditional,
                        rope_scaling=self.rope_scaling,
                    )

                if weight_buffers:
                    in_ln_w = weight_buffers.get("input_layernorm") or self._get_weight_buffer("input_layernorm.weight")
                    qkv_w = weight_buffers.get("qkv") or self._get_weight_buffer("self_attn.qkv_proj.weight")
                    o_w = weight_buffers.get("o_proj") or self._get_weight_buffer("self_attn.o_proj.weight")
                    post_ln_w = weight_buffers.get("post_attention_layernorm") or self._get_weight_buffer("post_attention_layernorm.weight")
                    gate_w = weight_buffers.get("gate_proj") or self._get_weight_buffer("mlp.gate_proj.weight")
                    up_w = weight_buffers.get("up_proj") or self._get_weight_buffer("mlp.up_proj.weight")
                    down_w = weight_buffers.get("down_proj") or self._get_weight_buffer("mlp.down_proj.weight")
                else:
                    in_ln_w = self._get_weight_buffer("input_layernorm.weight")
                    qkv_w = self._get_weight_buffer("self_attn.qkv_proj.weight")
                    o_w = self._get_weight_buffer("self_attn.o_proj.weight")
                    post_ln_w = self._get_weight_buffer("post_attention_layernorm.weight")
                    gate_w = self._get_weight_buffer("mlp.gate_proj.weight")
                    up_w = self._get_weight_buffer("mlp.up_proj.weight")
                    down_w = self._get_weight_buffer("mlp.down_proj.weight")

                weight_bufs = (in_ln_w, qkv_w, o_w, post_ln_w, gate_w, up_w, down_w)
                if dev_mgr:
                    for wb in weight_bufs:
                        dev_mgr.pin_buffer(wb.tensor_name)
                    self.pin_events += len(weight_bufs)

                try:
                    if self.kv_cache.seq_len > 0:
                        if self.kv_cache.residency_manager is not None:
                            self.kv_cache.residency_manager.ensure_layer_resident(self.layer_idx)
                        k_hist, v_hist = self.kv_cache.get()
                    else:
                        k_hist, v_hist = None, None

                    weights = (
                        in_ln_w.device_handle,
                        qkv_w.device_handle,
                        o_w.device_handle,
                        post_ln_w.device_handle,
                        gate_w.device_handle,
                        up_w.device_handle,
                        down_w.device_handle,
                    )

                    layer_out_arr, k_rot, v_new = self.segment.execute(
                        x=x_buf.device_handle,
                        weights=weights,
                        k_history=k_hist,
                        v_history=v_hist,
                        offset=current_pos,
                    )
                    backend._mx.eval(layer_out_arr, k_rot, v_new)

                    self.kv_cache.append(k_rot, v_new)

                    self.device_op_count += 1
                    self.qkv_proj_calls += 1
                    self.q_proj_calls += 1
                    self.k_proj_calls += 1
                    self.v_proj_calls += 1
                    self.step_count += 1

                    return DeviceBuffer(
                        tensor_name=f"{pfx}_inc_out",
                        size_bytes=layer_out_arr.nbytes,
                        data=layer_out_arr,
                        is_resident=True,
                        last_used_step=time.monotonic(),
                        device_handle=layer_out_arr,
                    )
                finally:
                    if dev_mgr:
                        for wb in weight_bufs:
                            dev_mgr.unpin_buffer(wb.tensor_name)
                        self.unpin_events += len(weight_bufs)

            q_dim = self.num_heads * self.head_dim
            k_dim = self.num_kv_heads * self.head_dim
            v_dim = self.num_kv_heads * self.head_dim

            if use_mlx and has_packed and self.qkv_mode == "fused":
                in_ln_w = self._get_weight_buffer("input_layernorm.weight")
                qkv_w = self._get_weight_buffer("self_attn.qkv_proj.weight")
                if dev_mgr:
                    dev_mgr.pin_buffer(in_ln_w.tensor_name)
                    dev_mgr.pin_buffer(qkv_w.tensor_name)
                    self.pin_events += 2
                try:
                    qkv_buf = backend.execute_operation(
                        "fused_rmsnorm_qkv",
                        [x_buf, in_ln_w, qkv_w],
                        eps=self.eps,
                        output_name=f"{pfx}_inc_fused_qkv",
                    )
                    self.device_op_count += 1
                    self.qkv_proj_calls += 1
                    self.q_proj_calls += 1
                    self.k_proj_calls += 1
                    self.v_proj_calls += 1
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(in_ln_w.tensor_name)
                        dev_mgr.unpin_buffer(qkv_w.tensor_name)
                        self.unpin_events += 2

                y = qkv_buf.device_handle
                q_arr = y[..., :q_dim]
                k_arr = y[..., q_dim : q_dim + k_dim]
                v_arr = y[..., q_dim + k_dim : q_dim + k_dim + v_dim]
                backend._mx.eval(q_arr, k_arr, v_arr)

                q_buf = DeviceBuffer(tensor_name=f"{pfx}_inc_q", size_bytes=q_arr.nbytes, data=q_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=q_arr)
                k_buf = DeviceBuffer(tensor_name=f"{pfx}_inc_k", size_bytes=k_arr.nbytes, data=k_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=k_arr)
                v_buf = DeviceBuffer(tensor_name=f"{pfx}_inc_v", size_bytes=v_arr.nbytes, data=v_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=v_arr)

            elif use_mlx and has_packed and self.qkv_mode == "packed":
                in_ln_w = self._get_weight_buffer("input_layernorm.weight")
                if dev_mgr:
                    dev_mgr.pin_buffer(in_ln_w.tensor_name)
                    self.pin_events += 1
                try:
                    normed_attn = backend.execute_operation(
                        "rmsnorm", [x_buf, in_ln_w],
                        eps=self.eps, output_name=f"{pfx}_inc_normed_attn"
                    )
                    self.device_op_count += 1
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(in_ln_w.tensor_name)
                        self.unpin_events += 1

                qkv_w = self._get_weight_buffer("self_attn.qkv_proj.weight")
                if dev_mgr:
                    dev_mgr.pin_buffer(qkv_w.tensor_name)
                    self.pin_events += 1
                try:
                    qkv_buf = backend.execute_operation(
                        "packed_qkv",
                        [normed_attn, qkv_w],
                        output_name=f"{pfx}_inc_packed_qkv",
                    )
                    self.device_op_count += 1
                    self.qkv_proj_calls += 1
                    self.q_proj_calls += 1
                    self.k_proj_calls += 1
                    self.v_proj_calls += 1
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(qkv_w.tensor_name)
                        self.unpin_events += 1

                y = qkv_buf.device_handle
                q_arr = y[..., :q_dim]
                k_arr = y[..., q_dim : q_dim + k_dim]
                v_arr = y[..., q_dim + k_dim : q_dim + k_dim + v_dim]
                backend._mx.eval(q_arr, k_arr, v_arr)

                q_buf = DeviceBuffer(tensor_name=f"{pfx}_inc_q", size_bytes=q_arr.nbytes, data=q_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=q_arr)
                k_buf = DeviceBuffer(tensor_name=f"{pfx}_inc_k", size_bytes=k_arr.nbytes, data=k_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=k_arr)
                v_buf = DeviceBuffer(tensor_name=f"{pfx}_inc_v", size_bytes=v_arr.nbytes, data=v_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=v_arr)

            else:
                in_ln_w = self._get_weight_buffer("input_layernorm.weight")
                if dev_mgr:
                    dev_mgr.pin_buffer(in_ln_w.tensor_name)
                    self.pin_events += 1
                try:
                    normed_attn = backend.execute_operation(
                        "rmsnorm", [x_buf, in_ln_w],
                        eps=self.eps, output_name=f"{pfx}_inc_normed_attn"
                    )
                    self.device_op_count += 1
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(in_ln_w.tensor_name)
                        self.unpin_events += 1

                q_w = self._get_weight_buffer("self_attn.q_proj.weight")
                k_w = self._get_weight_buffer("self_attn.k_proj.weight")
                v_w = self._get_weight_buffer("self_attn.v_proj.weight")

                if dev_mgr:
                    dev_mgr.pin_buffer(q_w.tensor_name)
                    dev_mgr.pin_buffer(k_w.tensor_name)
                    dev_mgr.pin_buffer(v_w.tensor_name)
                try:
                    q_buf = backend.execute_operation("linear", [normed_attn, q_w], output_name=f"{pfx}_inc_q")
                    k_buf = backend.execute_operation("linear", [normed_attn, k_w], output_name=f"{pfx}_inc_k")
                    v_buf = backend.execute_operation("linear", [normed_attn, v_w], output_name=f"{pfx}_inc_v")
                    self.device_op_count += 3
                    self.q_proj_calls += 1
                    self.k_proj_calls += 1
                    self.v_proj_calls += 1
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(q_w.tensor_name)
                        dev_mgr.unpin_buffer(k_w.tensor_name)
                        dev_mgr.unpin_buffer(v_w.tensor_name)

            # -----------------------------------------------------------------
            # 3. Incremental KV-Cached Attention
            # -----------------------------------------------------------------
            attn_context = self._incremental_attention(
                q_buf, k_buf, v_buf, backend, current_pos, use_mlx, pfx, weight_buffers=weight_buffers
            )

            # -----------------------------------------------------------------
            # 4. Output Projection
            # -----------------------------------------------------------------
            o_w = self._get_weight_buffer("self_attn.o_proj.weight")
            if dev_mgr:
                dev_mgr.pin_buffer(o_w.tensor_name)
            try:
                attn_out = backend.execute_operation("linear", [attn_context, o_w], output_name=f"{pfx}_inc_attn_out")
                self.device_op_count += 1
            finally:
                if dev_mgr:
                    dev_mgr.unpin_buffer(o_w.tensor_name)

            # -----------------------------------------------------------------
            # 5. Residual 1
            # -----------------------------------------------------------------
            residual_1 = backend.execute_operation("vector_add", [x_buf, attn_out], output_name=f"{pfx}_inc_res1")
            self.device_op_count += 1

            # -----------------------------------------------------------------
            # 6. Post-Attention LayerNorm
            # -----------------------------------------------------------------
            post_ln_w = self._get_weight_buffer("post_attention_layernorm.weight")
            if dev_mgr:
                dev_mgr.pin_buffer(post_ln_w.tensor_name)
            try:
                normed_mlp = backend.execute_operation(
                    "rmsnorm", [residual_1, post_ln_w],
                    eps=self.eps, output_name=f"{pfx}_inc_normed_mlp"
                )
                self.device_op_count += 1
            finally:
                if dev_mgr:
                    dev_mgr.unpin_buffer(post_ln_w.tensor_name)

            # -----------------------------------------------------------------
            # 7. MLP Block (Dense vs Sparse MoE)
            # -----------------------------------------------------------------
            if self.is_moe:
                from llmrt.models.moe import ExpertSlice
                from llmrt.models.moe_mapping import MoETensorMapper

                gate_name = MoETensorMapper.get_router_gate_name(self._moe_schema, self.layer_idx)
                if gate_name not in self.tensor_meta:
                    for cand in (
                        f"model.layers.{self.layer_idx}.mlp.gate.weight",
                        f"model.layers.{self.layer_idx}.mlp.router.weight",
                        f"model.layers.{self.layer_idx}.block_sparse_moe.gate.weight",
                        f"language_model.model.layers.{self.layer_idx}.mlp.gate.weight",
                        f"language_model.model.layers.{self.layer_idx}.mlp.router.weight",
                        f"language_model.model.layers.{self.layer_idx}.block_sparse_moe.gate.weight",
                    ):
                        if cand in self.tensor_meta:
                            gate_name = cand
                            break
                gate_w = self._get_weight_buffer(gate_name)
                if dev_mgr:
                    dev_mgr.pin_buffer(gate_w.tensor_name)

                try:
                    def expert_fetcher(expert_idx: int) -> ExpertSlice:
                        return self.expert_cache.get_expert(self.layer_idx, expert_idx)

                    normed_mlp_arr = normed_mlp.device_handle if hasattr(normed_mlp, "device_handle") else normed_mlp
                    gate_w_handle = getattr(gate_w, "quant_weight", None) or (gate_w.device_handle if hasattr(gate_w, "device_handle") else gate_w)

                    moe_accum, routing_dec = self.moe_block.forward(normed_mlp_arr, gate_w_handle, expert_fetcher)

                    shared_names = MoETensorMapper.resolve_shared_expert_names(
                        self._moe_schema, self.layer_idx, self.manifest
                    )
                    if shared_names is not None:
                        sg_name, su_name, sd_name = shared_names
                        sg_buf = self._get_weight_buffer(sg_name)
                        su_buf = self._get_weight_buffer(su_name)
                        sd_buf = self._get_weight_buffer(sd_name)
                        shared_slice = ExpertSlice(expert_idx=-1, gate_proj=sg_buf, up_proj=su_buf, down_proj=sd_buf)
                        shared_out = shared_slice.compute(normed_mlp_arr)
                        moe_accum = moe_accum + shared_out

                    mlp_out = DeviceBuffer(
                        tensor_name=f"{pfx}_inc_moe_out",
                        size_bytes=getattr(moe_accum, "nbytes", 0),
                        data=moe_accum,
                        is_resident=True,
                        last_used_step=time.monotonic(),
                        device_handle=moe_accum,
                    )
                    self.device_op_count += 3
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(gate_w.tensor_name)

            else:
                gate_w = self._get_weight_buffer("mlp.gate_proj.weight")
                up_w = self._get_weight_buffer("mlp.up_proj.weight")
                if dev_mgr:
                    dev_mgr.pin_buffer(gate_w.tensor_name)
                    dev_mgr.pin_buffer(up_w.tensor_name)
                try:
                    gate_buf = backend.execute_operation("linear", [normed_mlp, gate_w], output_name=f"{pfx}_inc_gate")
                    up_buf = backend.execute_operation("linear", [normed_mlp, up_w], output_name=f"{pfx}_inc_up")
                    self.device_op_count += 2
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(gate_w.tensor_name)
                        dev_mgr.unpin_buffer(up_w.tensor_name)

                silu_gate = backend.execute_operation("silu", [gate_buf], output_name=f"{pfx}_inc_silu_gate")
                hidden_buf = backend.execute_operation("elementwise_mul", [silu_gate, up_buf], output_name=f"{pfx}_inc_mlp_hidden")
                self.device_op_count += 2

                down_w = self._get_weight_buffer("mlp.down_proj.weight")
                if dev_mgr:
                    dev_mgr.pin_buffer(down_w.tensor_name)
                try:
                    mlp_out = backend.execute_operation("linear", [hidden_buf, down_w], output_name=f"{pfx}_inc_mlp_out")
                    self.device_op_count += 1
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(down_w.tensor_name)

            # -----------------------------------------------------------------
            # 8. Residual 2
            # -----------------------------------------------------------------
            layer_out = backend.execute_operation("vector_add", [residual_1, mlp_out], output_name=f"{pfx}_inc_out")
            self.device_op_count += 1

            self.step_count += 1
            return layer_out

        finally:
            if dev_mgr is not None and dev_mgr.is_resident(x_buf.tensor_name):
                dev_mgr.unpin_buffer(x_buf.tensor_name)

    # ------------------------------------------------------------------
    # Internal: incremental attention with KV cache
    # ------------------------------------------------------------------

    def _incremental_attention(
        self,
        q_buf: DeviceBuffer,
        k_buf: DeviceBuffer,
        v_buf: DeviceBuffer,
        backend: DeviceBackend,
        current_pos: int,
        use_mlx: bool,
        pfx: str,
        weight_buffers: dict[str, DeviceBuffer] | None = None,
    ) -> DeviceBuffer:
        """Apply RoPE at absolute position, update KV cache, compute attention over full history."""
        if use_mlx:
            return self._incremental_attention_mlx(
                q_buf, k_buf, v_buf, backend, current_pos, pfx, weight_buffers=weight_buffers
            )
        else:
            return self._incremental_attention_cpu(q_buf, k_buf, v_buf, backend, current_pos, pfx)

    def _incremental_attention_cpu(
        self,
        q_buf: DeviceBuffer,
        k_buf: DeviceBuffer,
        v_buf: DeviceBuffer,
        backend: DeviceBackend,
        current_pos: int,
        pfx: str,
    ) -> DeviceBuffer:
        """Simulated/CPU fallback for testing without Apple Silicon hardware."""
        # Append mock/simulated slice to KV cache
        assert self.kv_cache is not None
        num_kv = self.num_kv_heads
        head_d = self.head_dim or (q_buf.size_bytes // 4 // self.num_heads)
        mock_k = [[[0.0] * head_d] for _ in range(num_kv)]
        mock_v = [[[0.0] * head_d] for _ in range(num_kv)]
        self.kv_cache.append(mock_k, mock_v)
        self.device_op_count += 3

        return backend.execute_operation(
            "attention_core",
            [q_buf, k_buf, v_buf],
            output_name=f"{pfx}_inc_attn_ctx",
        )

    def _incremental_attention_mlx(
        self,
        q_buf: DeviceBuffer,
        k_buf: DeviceBuffer,
        v_buf: DeviceBuffer,
        backend: DeviceBackend,
        current_pos: int,
        pfx: str,
        weight_buffers: dict[str, DeviceBuffer] | None = None,
    ) -> DeviceBuffer:
        import mlx.core as mx

        q = q_buf.device_handle  # [1, hidden_dim]
        k = k_buf.device_handle
        v = v_buf.device_handle

        seq_new, hidden_dim = q.shape
        head_dim = self.head_dim
        num_heads = self.num_heads
        num_kv_heads = self.num_kv_heads

        # Reshape to [num_heads, seq_new, head_dim] for Q, and [num_kv_heads, seq_new, head_dim] for K, V
        q_h = q.reshape(seq_new, num_heads, head_dim).transpose(1, 0, 2)  # [H_q, 1, D]
        k_h = k.reshape(seq_new, num_kv_heads, head_dim).transpose(1, 0, 2)  # [H_kv, 1, D]
        v_h = v.reshape(seq_new, num_kv_heads, head_dim).transpose(1, 0, 2)  # [H_kv, 1, D]

        # Apply QK-Norm if present (e.g. Qwen2.5, Qwen3)
        q_norm_key = f"model.layers.{self.layer_idx}.self_attn.q_norm.weight"
        k_norm_key = f"model.layers.{self.layer_idx}.self_attn.k_norm.weight"
        if q_norm_key in self.tensor_meta:
            q_norm_w = (
                weight_buffers.get("q_norm")
                if weight_buffers and "q_norm" in weight_buffers
                else self._get_weight_buffer("self_attn.q_norm.weight")
            ).device_handle
            k_norm_w = (
                weight_buffers.get("k_norm")
                if weight_buffers and "k_norm" in weight_buffers
                else self._get_weight_buffer("self_attn.k_norm.weight")
            ).device_handle
            q_h = mx.fast.rms_norm(q_h, q_norm_w, self.eps)
            k_h = mx.fast.rms_norm(k_h, k_norm_w, self.eps)

        # Apply RoPE at absolute position current_pos (skip if no_rope layer)
        if getattr(self, "no_rope", False):
            q_rot = q_h
            k_rot = k_h
        else:
            q_rot = _rope_mlx(q_h, offset=current_pos, theta=self.theta, traditional=self.rope_traditional, rope_freqs=self.rope_freqs)   # [H_q, 1, D]
            k_rot = _rope_mlx(k_h, offset=current_pos, theta=self.theta, traditional=self.rope_traditional, rope_freqs=self.rope_freqs)   # [H_kv, 1, D]
            self.device_op_count += 2  # 2 RoPE ops

        # Append K, V to KV cache
        assert self.kv_cache is not None
        self.kv_cache.append(k_rot, v_h)

        # Scaled dot-product attention via logical page table (M9)
        from llmrt.execution.page_table import paged_attention
        scale = 1.0 / math.sqrt(head_dim)

        softmax_offset = None
        if getattr(self, "has_softmax_offset", False):
            sink_buf = self._get_weight_buffer("self_attn.softmax_offset")
            softmax_offset = sink_buf.device_handle

        if self.kv_cache.residency_manager is not None and self.kv_cache.page_table.page_count > 0:
            # Ensure layer residency
            self.kv_cache.residency_manager.ensure_layer_resident(self.layer_idx)
            ctx_4d = paged_attention(
                q_rot[None, ...],
                self.kv_cache.page_table,
                scale=scale,
                backend=backend,
                use_online_softmax=True,
                softmax_offset=softmax_offset,
            )
        elif self.kv_cache.page_table.page_count > 0 and softmax_offset is not None:
            ctx_4d = paged_attention(
                q_rot[None, ...],
                self.kv_cache.page_table,
                scale=scale,
                backend=backend,
                use_online_softmax=True,
                softmax_offset=softmax_offset,
            )
        else:
            k_full, v_full = self.kv_cache.get()   # [H_kv, S_total, D]
            q_rot_4d = q_rot[None, ...]
            k_full_4d = k_full[None, ...]
            v_full_4d = v_full[None, ...]
            ctx_4d = mx.fast.scaled_dot_product_attention(
                q_rot_4d, k_full_4d, v_full_4d, scale=scale, mask=None
            )

        ctx = ctx_4d.squeeze(0)  # [H_q, 1, D]
        mx.eval(ctx)
        self.device_op_count += 1  # attention_core op

        # Reshape back to [1, hidden_dim]
        out = ctx.transpose(1, 0, 2).reshape(seq_new, num_heads * head_dim)
        mx.eval(out)

        return DeviceBuffer(
            tensor_name=f"{pfx}_inc_attn_ctx",
            size_bytes=out.nbytes,
            data=out,
            is_resident=True,
            last_used_step=0.0,
            device_handle=out,
        )

    # ------------------------------------------------------------------
    # Batched chunk prefill forward (M9)
    # ------------------------------------------------------------------

    def forward_chunk(
        self,
        x_buf: DeviceBuffer,
        backend: DeviceBackend,
        weight_buffers: dict[str, DeviceBuffer] | None = None,
    ) -> DeviceBuffer:
        """Forward pass for a batched chunk of tokens [seq_len, hidden_dim].

        Computes Q, K, V via GEMM, applies RoPE across all tokens in the chunk,
        appends K and V to the layer's KV cache / page table, and executes
        causal paged attention across past KV + current chunk.
        """
        pfx = f"layer_{self.layer_idx}"
        dev_mgr = self.memory_manager.device

        # Initialise KV cache if not yet initialised
        if self.kv_cache is None:
            if self.head_dim is None:
                q_meta_name = f"model.layers.{self.layer_idx}.self_attn.q_proj.weight"
                q_meta = self.tensor_meta.get(q_meta_name)
                if q_meta is not None and len(q_meta.shape) == 2:
                    hidden_dim = q_meta.shape[1]
                    self.head_dim = hidden_dim // self.num_heads
                    if self.rope_freqs is None and self.rope_scaling:
                        from llmrt.execution.segment import compute_llama_rope_freqs
                        self.rope_freqs = compute_llama_rope_freqs(self.head_dim, self.theta, self.rope_scaling)
                else:
                    raise OperatorError("Cannot infer head_dim: q_proj weight not found")
            self.kv_cache = KVCache(
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                num_kv_heads=self.num_kv_heads,
                layer_idx=self.layer_idx,
                residency_manager=self.residency_manager,
                block_size=self.block_size,
                enable_attention_sink=self.enable_attention_sink,
                sink_tokens=self.sink_tokens,
                sliding_window_size=self.sliding_window_size,
                quantize_kv=self.quantize_kv,
                kv_quant_bits=self.kv_quant_bits,
                kv_quant_group_size=self.kv_quant_group_size,
            )

        current_offset = self.kv_cache.seq_len  # starting offset of this chunk

        if dev_mgr is not None and dev_mgr.is_resident(x_buf.tensor_name):
            dev_mgr.pin_buffer(x_buf.tensor_name)

        try:
            use_mlx = hasattr(backend, "_mx")
            has_packed = (
                self.memory_manager.packed_registry is not None
                and self.memory_manager.packed_registry.has(f"model.layers.{self.layer_idx}.self_attn.qkv_proj.weight")
            )

            # M16 & M17: Fast-path execution segment
            if self.execution_mode in ("segmented", "pipelined") and use_mlx and has_packed and not self.is_moe:
                if self.segment is None:
                    from llmrt.execution.segment import ExecutionSegment
                    self.segment = ExecutionSegment(
                        layer_id=self.layer_idx,
                        num_heads=self.num_heads,
                        num_kv_heads=self.num_kv_heads,
                        head_dim=self.head_dim,
                        eps=self.eps,
                        theta=self.theta,
                        traditional_rope=self.rope_traditional,
                        rope_scaling=self.rope_scaling,
                    )

                # Ensure layer weights are resident & pin them
                if weight_buffers:
                    in_ln_w = weight_buffers.get("input_layernorm") or self._get_weight_buffer("input_layernorm.weight")
                    qkv_w = weight_buffers.get("qkv") or self._get_weight_buffer("self_attn.qkv_proj.weight")
                    o_w = weight_buffers.get("o_proj") or self._get_weight_buffer("self_attn.o_proj.weight")
                    post_ln_w = weight_buffers.get("post_attention_layernorm") or self._get_weight_buffer("post_attention_layernorm.weight")
                    gate_w = weight_buffers.get("gate_proj") or self._get_weight_buffer("mlp.gate_proj.weight")
                    up_w = weight_buffers.get("up_proj") or self._get_weight_buffer("mlp.up_proj.weight")
                    down_w = weight_buffers.get("down_proj") or self._get_weight_buffer("mlp.down_proj.weight")
                else:
                    in_ln_w = self._get_weight_buffer("input_layernorm.weight")
                    qkv_w = self._get_weight_buffer("self_attn.qkv_proj.weight")
                    o_w = self._get_weight_buffer("self_attn.o_proj.weight")
                    post_ln_w = self._get_weight_buffer("post_attention_layernorm.weight")
                    gate_w = self._get_weight_buffer("mlp.gate_proj.weight")
                    up_w = self._get_weight_buffer("mlp.up_proj.weight")
                    down_w = self._get_weight_buffer("mlp.down_proj.weight")

                weight_bufs = (in_ln_w, qkv_w, o_w, post_ln_w, gate_w, up_w, down_w)
                if dev_mgr:
                    for wb in weight_bufs:
                        dev_mgr.pin_buffer(wb.tensor_name)
                    self.pin_events += len(weight_bufs)

                try:
                    # Retrieve KV history
                    if self.kv_cache.seq_len > 0:
                        if self.kv_cache.residency_manager is not None:
                            self.kv_cache.residency_manager.ensure_layer_resident(self.layer_idx)
                        k_hist, v_hist = self.kv_cache.get()
                    else:
                        k_hist, v_hist = None, None

                    weights = (
                        in_ln_w.device_handle,
                        qkv_w.device_handle,
                        o_w.device_handle,
                        post_ln_w.device_handle,
                        gate_w.device_handle,
                        up_w.device_handle,
                        down_w.device_handle,
                    )

                    layer_out_arr, k_rot, v_new = self.segment.execute(
                        x=x_buf.device_handle,
                        weights=weights,
                        k_history=k_hist,
                        v_history=v_hist,
                        offset=current_offset,
                    )
                    backend._mx.eval(layer_out_arr, k_rot, v_new)

                    # Update KV cache
                    self.kv_cache.append(k_rot, v_new)

                    # Update counters
                    self.device_op_count += 1
                    self.qkv_proj_calls += 1
                    self.q_proj_calls += 1
                    self.k_proj_calls += 1
                    self.v_proj_calls += 1
                    self.step_count += x_buf.device_handle.shape[0]

                    return DeviceBuffer(
                        tensor_name=f"{pfx}_chunk_out",
                        size_bytes=layer_out_arr.nbytes,
                        data=layer_out_arr,
                        is_resident=True,
                        last_used_step=time.monotonic(),
                        device_handle=layer_out_arr,
                    )
                finally:
                    if dev_mgr:
                        for wb in weight_bufs:
                            dev_mgr.unpin_buffer(wb.tensor_name)
                        self.unpin_events += len(weight_bufs)
            q_dim = self.num_heads * self.head_dim
            k_dim = self.num_kv_heads * self.head_dim
            v_dim = self.num_kv_heads * self.head_dim

            if use_mlx and has_packed and self.qkv_mode == "fused":
                in_ln_w = self._get_weight_buffer("input_layernorm.weight")
                qkv_w = self._get_weight_buffer("self_attn.qkv_proj.weight")
                if dev_mgr:
                    dev_mgr.pin_buffer(in_ln_w.tensor_name)
                    dev_mgr.pin_buffer(qkv_w.tensor_name)
                    self.pin_events += 2
                try:
                    qkv_buf = backend.execute_operation(
                        "fused_rmsnorm_qkv",
                        [x_buf, in_ln_w, qkv_w],
                        eps=self.eps,
                        output_name=f"{pfx}_chunk_fused_qkv",
                    )
                    self.device_op_count += 1
                    self.qkv_proj_calls += 1
                    self.q_proj_calls += 1
                    self.k_proj_calls += 1
                    self.v_proj_calls += 1
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(in_ln_w.tensor_name)
                        dev_mgr.unpin_buffer(qkv_w.tensor_name)
                        self.unpin_events += 2

                y = qkv_buf.device_handle
                q_arr = y[..., :q_dim]
                k_arr = y[..., q_dim : q_dim + k_dim]
                v_arr = y[..., q_dim + k_dim : q_dim + k_dim + v_dim]
                backend._mx.eval(q_arr, k_arr, v_arr)

                q_buf = DeviceBuffer(tensor_name=f"{pfx}_chunk_q", size_bytes=q_arr.nbytes, data=q_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=q_arr)
                k_buf = DeviceBuffer(tensor_name=f"{pfx}_chunk_k", size_bytes=k_arr.nbytes, data=k_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=k_arr)
                v_buf = DeviceBuffer(tensor_name=f"{pfx}_chunk_v", size_bytes=v_arr.nbytes, data=v_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=v_arr)

            elif use_mlx and has_packed and self.qkv_mode == "packed":
                in_ln_w = self._get_weight_buffer("input_layernorm.weight")
                if dev_mgr:
                    dev_mgr.pin_buffer(in_ln_w.tensor_name)
                    self.pin_events += 1
                try:
                    normed_attn = backend.execute_operation(
                        "rmsnorm", [x_buf, in_ln_w],
                        eps=self.eps, output_name=f"{pfx}_chunk_normed_attn"
                    )
                    self.device_op_count += 1
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(in_ln_w.tensor_name)
                        self.unpin_events += 1

                qkv_w = self._get_weight_buffer("self_attn.qkv_proj.weight")
                if dev_mgr:
                    dev_mgr.pin_buffer(qkv_w.tensor_name)
                    self.pin_events += 1
                try:
                    qkv_buf = backend.execute_operation(
                        "packed_qkv",
                        [normed_attn, qkv_w],
                        output_name=f"{pfx}_chunk_packed_qkv",
                    )
                    self.device_op_count += 1
                    self.qkv_proj_calls += 1
                    self.q_proj_calls += 1
                    self.k_proj_calls += 1
                    self.v_proj_calls += 1
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(qkv_w.tensor_name)
                        self.unpin_events += 1

                y = qkv_buf.device_handle
                q_arr = y[..., :q_dim]
                k_arr = y[..., q_dim : q_dim + k_dim]
                v_arr = y[..., q_dim + k_dim : q_dim + k_dim + v_dim]
                backend._mx.eval(q_arr, k_arr, v_arr)

                q_buf = DeviceBuffer(tensor_name=f"{pfx}_chunk_q", size_bytes=q_arr.nbytes, data=q_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=q_arr)
                k_buf = DeviceBuffer(tensor_name=f"{pfx}_chunk_k", size_bytes=k_arr.nbytes, data=k_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=k_arr)
                v_buf = DeviceBuffer(tensor_name=f"{pfx}_chunk_v", size_bytes=v_arr.nbytes, data=v_arr, is_resident=True, last_used_step=time.monotonic(), device_handle=v_arr)

            else:
                in_ln_w = self._get_weight_buffer("input_layernorm.weight")
                if dev_mgr:
                    dev_mgr.pin_buffer(in_ln_w.tensor_name)
                    self.pin_events += 1
                try:
                    normed_attn = backend.execute_operation(
                        "rmsnorm", [x_buf, in_ln_w],
                        eps=self.eps, output_name=f"{pfx}_chunk_normed_attn"
                    )
                    self.device_op_count += 1
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(in_ln_w.tensor_name)
                        self.unpin_events += 1

                q_w = self._get_weight_buffer("self_attn.q_proj.weight")
                k_w = self._get_weight_buffer("self_attn.k_proj.weight")
                v_w = self._get_weight_buffer("self_attn.v_proj.weight")

                if dev_mgr:
                    dev_mgr.pin_buffer(q_w.tensor_name)
                    dev_mgr.pin_buffer(k_w.tensor_name)
                    dev_mgr.pin_buffer(v_w.tensor_name)
                try:
                    q_buf = backend.execute_operation("linear", [normed_attn, q_w], output_name=f"{pfx}_chunk_q")
                    k_buf = backend.execute_operation("linear", [normed_attn, k_w], output_name=f"{pfx}_chunk_k")
                    v_buf = backend.execute_operation("linear", [normed_attn, v_w], output_name=f"{pfx}_chunk_v")
                    self.device_op_count += 3
                    self.q_proj_calls += 1
                    self.k_proj_calls += 1
                    self.v_proj_calls += 1
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(q_w.tensor_name)
                        dev_mgr.unpin_buffer(k_w.tensor_name)
                        dev_mgr.unpin_buffer(v_w.tensor_name)

            # 3. Batched RoPE & Causal Paged Attention
            import mlx.core as mx
            q = q_buf.device_handle  # [chunk_len, H_q * D]
            k = k_buf.device_handle  # [chunk_len, H_kv * D]
            v = v_buf.device_handle  # [chunk_len, H_kv * D]

            chunk_len, hidden_dim = q.shape
            head_dim = self.head_dim
            num_heads = self.num_heads
            num_kv_heads = self.num_kv_heads

            q_h = q.reshape(chunk_len, num_heads, head_dim).transpose(1, 0, 2)     # [H_q, S, D]
            k_h = k.reshape(chunk_len, num_kv_heads, head_dim).transpose(1, 0, 2)  # [H_kv, S, D]
            v_h = v.reshape(chunk_len, num_kv_heads, head_dim).transpose(1, 0, 2)  # [H_kv, S, D]

            # Apply QK-Norm if present (e.g. Qwen2.5, Qwen3)
            q_norm_key = f"model.layers.{self.layer_idx}.self_attn.q_norm.weight"
            k_norm_key = f"model.layers.{self.layer_idx}.self_attn.k_norm.weight"
            if q_norm_key in self.tensor_meta:
                q_norm_w = (
                    weight_buffers.get("q_norm")
                    if weight_buffers and "q_norm" in weight_buffers
                    else self._get_weight_buffer("self_attn.q_norm.weight")
                ).device_handle
                k_norm_w = (
                    weight_buffers.get("k_norm")
                    if weight_buffers and "k_norm" in weight_buffers
                    else self._get_weight_buffer("self_attn.k_norm.weight")
                ).device_handle
                q_h = mx.fast.rms_norm(q_h, q_norm_w, self.eps)
                k_h = mx.fast.rms_norm(k_h, k_norm_w, self.eps)

            if getattr(self, "no_rope", False):
                q_rot = q_h
                k_rot = k_h
            else:
                q_rot = _rope_mlx(q_h, offset=current_offset, theta=self.theta, traditional=self.rope_traditional, rope_freqs=self.rope_freqs)
                k_rot = _rope_mlx(k_h, offset=current_offset, theta=self.theta, traditional=self.rope_traditional, rope_freqs=self.rope_freqs)
                self.device_op_count += 2

            # Append rotated K and unrotated V to KV cache / page table
            self.kv_cache.append(k_rot, v_h)

            # Attention over full history up to this chunk
            from llmrt.execution.page_table import paged_attention
            scale = 1.0 / math.sqrt(head_dim)

            softmax_offset = None
            if getattr(self, "has_softmax_offset", False):
                sink_buf = self._get_weight_buffer("self_attn.softmax_offset")
                softmax_offset = sink_buf.device_handle

            if self.kv_cache.residency_manager is not None:
                self.kv_cache.residency_manager.ensure_layer_resident(self.layer_idx)

            ctx_4d = paged_attention(
                q_rot[None, ...],
                self.kv_cache.page_table,
                scale=scale,
                backend=backend,
                use_online_softmax=False,  # uses chunked causal mask SDPA
                softmax_offset=softmax_offset,
            )
            ctx = ctx_4d.squeeze(0)  # [H_q, S, D]
            mx.eval(ctx)
            self.device_op_count += 1

            attn_context_arr = ctx.transpose(1, 0, 2).reshape(chunk_len, hidden_dim)
            mx.eval(attn_context_arr)

            attn_context = DeviceBuffer(
                tensor_name=f"{pfx}_chunk_attn_ctx",
                size_bytes=attn_context_arr.nbytes,
                data=attn_context_arr,
                is_resident=True,
                last_used_step=0.0,
                device_handle=attn_context_arr,
            )

            # 4. Output Projection
            o_w = self._get_weight_buffer("self_attn.o_proj.weight")
            if dev_mgr:
                dev_mgr.pin_buffer(o_w.tensor_name)
            try:
                attn_out = backend.execute_operation("linear", [attn_context, o_w], output_name=f"{pfx}_chunk_attn_out")
                self.device_op_count += 1
            finally:
                if dev_mgr:
                    dev_mgr.unpin_buffer(o_w.tensor_name)

            # 5. Residual 1
            residual_1 = backend.execute_operation("vector_add", [x_buf, attn_out], output_name=f"{pfx}_chunk_res1")
            self.device_op_count += 1

            # 6. Post-Attention LayerNorm
            post_ln_w = self._get_weight_buffer("post_attention_layernorm.weight")
            if dev_mgr:
                dev_mgr.pin_buffer(post_ln_w.tensor_name)
            try:
                normed_mlp = backend.execute_operation(
                    "rmsnorm", [residual_1, post_ln_w],
                    eps=self.eps, output_name=f"{pfx}_chunk_normed_mlp"
                )
                self.device_op_count += 1
            finally:
                if dev_mgr:
                    dev_mgr.unpin_buffer(post_ln_w.tensor_name)

            # 7. MLP Block (Batched GEMM: Dense vs Sparse MoE)
            if self.is_moe:
                from llmrt.models.moe import ExpertSlice
                from llmrt.models.moe_mapping import MoETensorMapper

                gate_name = MoETensorMapper.get_router_gate_name(self._moe_schema, self.layer_idx)
                if gate_name not in self.tensor_meta:
                    for cand in (
                        f"model.layers.{self.layer_idx}.mlp.gate.weight",
                        f"model.layers.{self.layer_idx}.mlp.router.weight",
                        f"model.layers.{self.layer_idx}.block_sparse_moe.gate.weight",
                    ):
                        if cand in self.tensor_meta:
                            gate_name = cand
                            break
                gate_w = self._get_weight_buffer(gate_name)
                if dev_mgr:
                    dev_mgr.pin_buffer(gate_w.tensor_name)

                try:
                    def expert_fetcher(expert_idx: int) -> ExpertSlice:
                        return self.expert_cache.get_expert(self.layer_idx, expert_idx)

                    normed_mlp_arr = normed_mlp.device_handle if hasattr(normed_mlp, "device_handle") else normed_mlp
                    gate_w_handle = getattr(gate_w, "quant_weight", None) or (gate_w.device_handle if hasattr(gate_w, "device_handle") else gate_w)

                    moe_accum, routing_dec = self.moe_block.forward(normed_mlp_arr, gate_w_handle, expert_fetcher)

                    shared_names = MoETensorMapper.resolve_shared_expert_names(
                        self._moe_schema, self.layer_idx, self.manifest
                    )
                    if shared_names is not None:
                        sg_name, su_name, sd_name = shared_names
                        sg_buf = self._get_weight_buffer(sg_name)
                        su_buf = self._get_weight_buffer(su_name)
                        sd_buf = self._get_weight_buffer(sd_name)
                        shared_slice = ExpertSlice(expert_idx=-1, gate_proj=sg_buf, up_proj=su_buf, down_proj=sd_buf)
                        shared_out = shared_slice.compute(normed_mlp_arr)
                        moe_accum = moe_accum + shared_out

                    mlp_out = DeviceBuffer(
                        tensor_name=f"{pfx}_chunk_moe_out",
                        size_bytes=getattr(moe_accum, "nbytes", 0),
                        data=moe_accum,
                        is_resident=True,
                        last_used_step=time.monotonic(),
                        device_handle=moe_accum,
                    )
                    self.device_op_count += 3
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(gate_w.tensor_name)

            else:
                gate_w = self._get_weight_buffer("mlp.gate_proj.weight")
                up_w = self._get_weight_buffer("mlp.up_proj.weight")
                down_w = self._get_weight_buffer("mlp.down_proj.weight")
                if dev_mgr:
                    dev_mgr.pin_buffer(gate_w.tensor_name)
                    dev_mgr.pin_buffer(up_w.tensor_name)
                    dev_mgr.pin_buffer(down_w.tensor_name)
                try:
                    # Check if backend supports fused MLP / SwiGLU (M13 optimization)
                    try:
                        mlp_out = backend.execute_operation(
                            "fused_mlp",
                            [normed_mlp, gate_w, up_w, down_w],
                            output_name=f"{pfx}_chunk_mlp_out",
                        )
                        self.device_op_count += 1
                    except (NotImplementedError, ValueError, Exception):
                        gate_buf = backend.execute_operation("linear", [normed_mlp, gate_w], output_name=f"{pfx}_chunk_gate")
                        up_buf = backend.execute_operation("linear", [normed_mlp, up_w], output_name=f"{pfx}_chunk_up")
                        silu_gate = backend.execute_operation("silu", [gate_buf], output_name=f"{pfx}_chunk_silu_gate")
                        hidden_buf = backend.execute_operation("elementwise_mul", [silu_gate, up_buf], output_name=f"{pfx}_chunk_mlp_hidden")
                        mlp_out = backend.execute_operation("linear", [hidden_buf, down_w], output_name=f"{pfx}_chunk_mlp_out")
                        self.device_op_count += 5
                finally:
                    if dev_mgr:
                        dev_mgr.unpin_buffer(gate_w.tensor_name)
                        dev_mgr.unpin_buffer(up_w.tensor_name)
                        dev_mgr.unpin_buffer(down_w.tensor_name)

            # 8. Residual 2
            layer_out = backend.execute_operation("vector_add", [residual_1, mlp_out], output_name=f"{pfx}_chunk_out")
            self.device_op_count += 1

            self.step_count += chunk_len
            return layer_out

        finally:
            if dev_mgr is not None and dev_mgr.is_resident(x_buf.tensor_name):
                dev_mgr.unpin_buffer(x_buf.tensor_name)
        """CPU-only path (SimulatedDeviceBackend): used for regression and oracle tests."""
        # Return a simulated output — correctness is validated via MLX path
        # For simulated backend we just produce the right shape output via backend
        return backend.execute_operation(
            "attention_core",
            [q_buf, k_buf, v_buf],
            output_name=f"{pfx}_inc_attn_ctx",
        )

    def reset(self) -> None:
        """Reset KV cache to begin a new generation sequence."""
        if self.kv_cache is not None:
            self.kv_cache.reset()
        self.step_count = 0
        self.device_op_count = 0
        self.q_proj_calls = 0
        self.k_proj_calls = 0
        self.v_proj_calls = 0
        self.pin_events = 0
        self.unpin_events = 0
        self.cpu_fallback_count = 0

