"""M16 — ExecutionSegment & Fast-Path Control Plane Abstraction.

Encapsulates fused, compiled MLX execution segments that run contiguous transformer
blocks on the GPU without crossing back into Python between individual tensor ops.

Key Responsibilities:
- Runtime Control Plane owns:
  * WHAT tensors must be resident in device cache
  * WHAT must be prefetched for upcoming layers
  * WHAT KV pages are tracked in the logical page table
  * WHEN to evict/page out memory
- ExecutionSegment owns:
  * Compiled GPU execution of the transformer layer computation:
    RMSNorm -> Packed QKV -> RoPE -> Attention -> O-proj -> Residual -> RMSNorm -> SwiGLU -> Down-proj -> Residual
  * Compilation cache management via mx.compile
  * Seamless integration with KVCache & KVPageTable
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)


def compute_llama_rope_freqs(
    head_dim: int,
    theta: float = 10000.0,
    rope_scaling: dict[str, Any] | None = None,
) -> Any | None:
    """Compute RoPE frequency tensor for Llama 3 scaling if applicable."""
    if not rope_scaling:
        return None
    import mlx.core as mx
    rope_type = rope_scaling.get("type") or rope_scaling.get("rope_type", "default")
    if rope_type == "llama3":
        factor = float(rope_scaling["factor"])
        low_freq_factor = float(rope_scaling.get("low_freq_factor", 1.0))
        high_freq_factor = float(rope_scaling.get("high_freq_factor", 4.0))
        old_context_len = float(rope_scaling.get("original_max_position_embeddings", 8192))

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor

        freqs = theta ** (mx.arange(0, head_dim, 2) / head_dim)
        wavelens = 2.0 * mx.pi * freqs

        freqs = mx.where(wavelens > low_freq_wavelen, freqs * factor, freqs)
        is_medium_freq = (wavelens > high_freq_wavelen) & (wavelens < low_freq_wavelen)
        smooth_factors = (old_context_len / wavelens - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        smooth_freqs = freqs / ((1.0 - smooth_factors) / factor + smooth_factors)
        out = mx.where(is_medium_freq, smooth_freqs, freqs)
        mx.eval(out)
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        return out
    return None


def _transformer_layer_segment_core(
    x: Any,
    in_norm_w: Any,
    qkv_w: Any,
    o_w: Any,
    post_norm_w: Any,
    gate_w: Any,
    up_w: Any,
    down_w: Any,
    k_history: Any | None,
    v_history: Any | None,
    offset: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    theta: float,
    traditional_rope: bool,
    rope_freqs: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Pure MLX functional implementation of an entire transformer layer.

    All tensor operations inside this function are compiled by MLX into a single
    optimized execution segment, eliminating Python interpretation boundaries.
    """
    import mlx.core as mx

    # Helper for projection (supports FP16/BF16/FP32 dense mx.array and QuantizedWeight)
    def _proj(inp: Any, w: Any) -> Any:
        if hasattr(w, "scales"):
            w_arr = w.weight
            if hasattr(w_arr, "dtype") and w_arr.dtype == mx.uint8:
                w_arr = w_arr.view(mx.uint32)
                mx.eval(w_arr)
            return mx.quantized_matmul(
                inp,
                w_arr,
                scales=w.scales,
                biases=w.biases,
                transpose=True,
                group_size=w.group_size,
                bits=w.bits,
            )
        return mx.matmul(inp, w.T)

    # 1. Input RMSNorm
    norm1 = mx.fast.rms_norm(x, in_norm_w, eps)

    # 2. Packed QKV projection
    qkv = _proj(norm1, qkv_w)
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    q = qkv[..., :q_dim]
    k = qkv[..., q_dim : q_dim + kv_dim]
    v = qkv[..., q_dim + kv_dim :]

    S = x.shape[0]
    q_h = q.reshape(S, num_heads, head_dim).transpose(1, 0, 2)
    k_h = k.reshape(S, num_kv_heads, head_dim).transpose(1, 0, 2)
    v_h = v.reshape(S, num_kv_heads, head_dim).transpose(1, 0, 2)

    # 3. RoPE
    if rope_freqs is not None:
        q_rot = mx.fast.rope(q_h, head_dim, traditional=traditional_rope, base=None, scale=1.0, offset=offset, freqs=rope_freqs)
        k_rot = mx.fast.rope(k_h, head_dim, traditional=traditional_rope, base=None, scale=1.0, offset=offset, freqs=rope_freqs)
    else:
        q_rot = mx.fast.rope(q_h, head_dim, traditional=traditional_rope, base=theta, scale=1.0, offset=offset)
        k_rot = mx.fast.rope(k_h, head_dim, traditional=traditional_rope, base=theta, scale=1.0, offset=offset)

    # 4. Attention over KV history + new tokens
    if k_history is not None and k_history.size > 0:
        k_full = mx.concatenate([k_history, k_rot], axis=1)
        v_full = mx.concatenate([v_history, v_h], axis=1)
    else:
        k_full = k_rot
        v_full = v_h

    scale = 1.0 / math.sqrt(head_dim)
    total_kv = k_full.shape[1]

    if S > 1 and total_kv > 2048:
        from llmrt.execution.tiled_attention import tiled_online_softmax_attention
        ctx_4d = tiled_online_softmax_attention(
            q_rot[None, ...],
            k_full[None, ...],
            v_full[None, ...],
            scale=scale,
            is_causal=True,
            offset=total_kv - S,
        )
    else:
        if S > 1:
            # Causal mask for chunked prefill
            col_idx = mx.arange(total_kv)[None, :]
            row_limits = mx.arange(total_kv - S, total_kv)[:, None]
            mask = (col_idx <= row_limits)[None, None, ...]
        else:
            # Single-token decode attends to all historical tokens
            mask = None

        ctx_4d = mx.fast.scaled_dot_product_attention(
            q_rot[None, ...], k_full[None, ...], v_full[None, ...], scale=scale, mask=mask
        )
    ctx = ctx_4d.squeeze(0).transpose(1, 0, 2).reshape(S, num_heads * head_dim)

    # 5. Output projection + Residual 1
    attn_out = _proj(ctx, o_w)
    res1 = x + attn_out

    # 6. Post-Attention RMSNorm
    norm2 = mx.fast.rms_norm(res1, post_norm_w, eps)

    # 7. SwiGLU MLP Block
    g = _proj(norm2, gate_w)
    u = _proj(norm2, up_w)
    mlp_h = (g * mx.sigmoid(g)) * u
    mlp_out = _proj(mlp_h, down_w)

    # 8. Residual 2
    out = res1 + mlp_out

    return out, k_rot, v_h


@dataclass
class SegmentTelemetry:
    segment_id: str
    layer_id: int
    compile_count: int = 0
    cache_hit: bool = False
    compile_time_ms: float = 0.0
    execution_time_ms: float = 0.0
    residency_prepare_time_ms: float = 0.0
    prefetch_time_ms: float = 0.0
    wait_time_ms: float = 0.0
    eviction_count: int = 0
    reload_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "layer_id": self.layer_id,
            "compile_count": self.compile_count,
            "cache_hit": self.cache_hit,
            "compile_time_ms": self.compile_time_ms,
            "execution_time_ms": self.execution_time_ms,
            "residency_prepare_time_ms": self.residency_prepare_time_ms,
            "prefetch_time_ms": self.prefetch_time_ms,
            "wait_time_ms": self.wait_time_ms,
            "eviction_count": self.eviction_count,
            "reload_count": self.reload_count,
        }


class ExecutionSegment:
    """Compiled single-layer transformer segment."""

    _compiled_cache: dict[str, Any] = {}

    def __init__(
        self,
        layer_id: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float = 1e-5,
        theta: float = 10000.0,
        traditional_rope: bool = False,
        rope_scaling: dict[str, Any] | None = None,
    ) -> None:
        self.layer_id = layer_id
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.eps = eps
        self.theta = theta
        self.traditional_rope = traditional_rope
        self.rope_scaling = rope_scaling
        self.rope_freqs = compute_llama_rope_freqs(head_dim, theta, rope_scaling)
        self.segment_id = f"layer_segment_{layer_id}"
        self.compile_count = 0
        self.telemetry = SegmentTelemetry(self.segment_id, layer_id)

        # Get or create compiled function
        has_freqs = self.rope_freqs is not None
        cache_key = f"layer_{num_heads}_{num_kv_heads}_{head_dim}_{eps}_{theta}_{traditional_rope}_{has_freqs}"
        if cache_key not in ExecutionSegment._compiled_cache:
            import mlx.core as mx
            t0 = time.perf_counter()
            ExecutionSegment._compiled_cache[cache_key] = mx.compile(_transformer_layer_segment_core)
            self.telemetry.compile_time_ms = (time.perf_counter() - t0) * 1000.0
            self.compile_count += 1
            self.telemetry.cache_hit = False
        else:
            self.telemetry.cache_hit = True

        self.telemetry.compile_count = self.compile_count
        self._compiled_fn = ExecutionSegment._compiled_cache[cache_key]

    def execute(
        self,
        x: Any,
        weights: tuple[Any, Any, Any, Any, Any, Any, Any],
        k_history: Any | None,
        v_history: Any | None,
        offset: int,
    ) -> tuple[Any, Any, Any]:
        """Execute compiled segment."""
        in_norm_w, qkv_w, o_w, post_norm_w, gate_w, up_w, down_w = weights
        t0 = time.perf_counter()
        out, k_new, v_new = self._compiled_fn(
            x,
            in_norm_w,
            qkv_w,
            o_w,
            post_norm_w,
            gate_w,
            up_w,
            down_w,
            k_history,
            v_history,
            offset,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.eps,
            self.theta,
            self.traditional_rope,
            self.rope_freqs,
        )
        self.telemetry.execution_time_ms = (time.perf_counter() - t0) * 1000.0
        return out, k_new, v_new
