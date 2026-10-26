"""M9 — Logical Page Table and Paged Attention for KV State.

Provides:
- KVPageTable: Maps logical token intervals [start_pos, end_pos) to physical KVBlock pages.
  Maintains logical position continuity across block boundaries and residency transitions.
- paged_attention: Performs attention over logical KV pages using online softmax accumulation,
  eliminating the requirement to concatenate all physical KV arrays into a single contiguous buffer.
- reference_full_attention: Oracle comparison that concatenates KV arrays.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any, Sequence

from llmrt.execution.kv_manager import KVBlock, KVMemoryError, KVResidencyManager, KVResidencyState

logger = logging.getLogger(__name__)


class PageTableError(RuntimeError):
    """Raised when page table lookups or operations fail."""
    pass


class KVPageTable:
    """Logical page table mapping token position intervals to physical KV blocks.

    Logical positions:
        [0 .. 15]   -> Block 0
        [16 .. 31]  -> Block 1
        ...
    Allows queries over arbitrary position spans [pos_start, pos_end) to resolve
    the ordered sequence of physical KVBlock pages.
    """

    def __init__(self, layer_idx: int, allow_discontinuous: bool = False) -> None:
        self.layer_idx = layer_idx
        self.allow_discontinuous = allow_discontinuous
        # Ordered list of physical pages for this layer
        self._pages: list[KVBlock] = []

    @property
    def pages(self) -> list[KVBlock]:
        return self._pages

    @property
    def total_tokens(self) -> int:
        return sum(p.token_count for p in self._pages)

    @property
    def page_count(self) -> int:
        return len(self._pages)

    def register_page(self, page: KVBlock) -> None:
        """Register a physical KV page in logical sequence."""
        if self._pages:
            last = self._pages[-1]
            if not self.allow_discontinuous and page.start_pos != last.end_pos:
                raise PageTableError(
                    f"Discontinuous page mapping for layer {self.layer_idx}: "
                    f"last page ends at {last.end_pos}, new page starts at {page.start_pos}"
                )
            elif self.allow_discontinuous and page.start_pos < last.end_pos:
                raise PageTableError(
                    f"Overlapping page mapping for layer {self.layer_idx}: "
                    f"last page ends at {last.end_pos}, new page starts at {page.start_pos}"
                )
        self._pages.append(page)

    def unregister_page(self, block_id: str) -> None:
        """Remove a page from page table upon sliding window eviction."""
        self._pages = [p for p in self._pages if p.block_id != block_id]

    def get_pages_for_range(self, start_pos: int, end_pos: int) -> list[KVBlock]:
        """Return the physical pages covering the logical token range [start_pos, end_pos)."""
        if start_pos < 0 or end_pos < start_pos:
            raise PageTableError(f"Invalid logical range [{start_pos}, {end_pos})")
        if start_pos == end_pos:
            return []

        matched: list[KVBlock] = []
        for p in self._pages:
            # Overlap condition: not (p.end_pos <= start_pos or p.start_pos >= end_pos)
            if p.end_pos > start_pos and p.start_pos < end_pos:
                matched.append(p)
        return matched

    def clear(self) -> None:
        self._pages.clear()

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "total_tokens": self.total_tokens,
            "page_count": len(self._pages),
            "entries": [
                {
                    "logical_range": [p.start_pos, p.end_pos],
                    "block_id": p.block_id,
                    "tokens": p.token_count,
                    "residency": p.residency_state.value,
                }
                for p in self._pages
            ],
        }


def paged_attention(
    q: Any,
    page_table: KVPageTable,
    scale: float | None = None,
    backend: Any = None,
    use_online_softmax: bool = True,
    softmax_offset: Any | None = None,
) -> Any:
    """Compute attention of query Q over logical KV pages.

    Parameters
    ----------
    q : mx.array
        Query tensor. For single-token decode: [1, num_heads, 1, head_dim] or [num_heads, 1, head_dim].
    page_table : KVPageTable
        Logical page table holding the KV pages for the layer.
    scale : float | None
        Attention scaling factor (default 1 / sqrt(head_dim)).
    backend : DeviceBackend | None
    use_online_softmax : bool
        If True, computes attention page-by-page using online softmax accumulation without
        materializing a single giant contiguous concatenated KV buffer.
        If False, falls back to concatenated SDPA.
    softmax_offset : mx.array | None
        Optional per-head attention sink logit tensor (shape [num_heads]) used by models like Flint.

    Returns
    -------
    out : mx.array
        Attention context vector.
    """
    import mlx.core as mx

    pages = [p for p in page_table.pages if p.token_count > 0]
    if not pages:
        raise PageTableError("Cannot compute paged attention: no resident pages in page table")

    # Shape normalisation: ensure q is 4D [1, num_heads, seq_q, head_dim]
    if q.ndim == 3:
        q_4d = q[None, ...]
    elif q.ndim == 4:
        q_4d = q
    else:
        raise ValueError(f"Expected Q to be 3D or 4D, got shape {q.shape}")

    num_heads = q_4d.shape[1]
    seq_q = q_4d.shape[2]
    head_dim = q_4d.shape[3]
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    # Check if native Metal execution backend is selected
    if backend is not None and getattr(backend, "backend_name", "").startswith("Native Metal"):
        if seq_q == 1 and use_online_softmax and hasattr(backend, "paged_attention_step") and softmax_offset is None:
            return backend.paged_attention_step(q_4d, pages, scale=scale)
        elif seq_q > 1 and getattr(backend, "prefill_variant", "mlx_reference") == "metal_tiled" and hasattr(backend, "prefill_paged_attention") and softmax_offset is None:
            return backend.prefill_paged_attention(q_4d, pages, scale=scale)

    # If query has multiple tokens (e.g. batched prefill chunk), or if softmax_offset is present, use chunked attention
    if seq_q > 1 or not use_online_softmax or softmax_offset is not None:
        k_parts = [p.k_device for p in pages if p.k_device is not None]
        v_parts = [p.v_device for p in pages if p.v_device is not None]
        if len(k_parts) == 1:
            k_full = k_parts[0]
            v_full = v_parts[0]
        else:
            k_full = mx.concatenate(k_parts, axis=1)
            v_full = mx.concatenate(v_parts, axis=1)

        k_4d = k_full[None, ...]
        v_4d = v_full[None, ...]
        total_kv = k_full.shape[1]

        mask = None
        if seq_q > 1:
            # Chunked causal mask: token i in Q attends to positions 0 .. (total_kv - seq_q + i)
            s_past = total_kv - seq_q
            col_idx = mx.arange(total_kv)[None, :]
            row_limits = mx.arange(s_past, total_kv)[:, None]
            mask = (col_idx <= row_limits)[None, None, ...]

        if softmax_offset is not None:
            # Learned attention sink logit (e.g. Flint)
            if num_heads != k_4d.shape[1]:
                n_rep = num_heads // k_4d.shape[1]
                k_exp = mx.repeat(k_4d[:, :, None, :, :], n_rep, axis=2).reshape(1, num_heads, total_kv, head_dim)
                v_exp = mx.repeat(v_4d[:, :, None, :, :], n_rep, axis=2).reshape(1, num_heads, total_kv, head_dim)
            else:
                k_exp = k_4d
                v_exp = v_4d

            scores = mx.matmul(q_4d.astype(mx.float32), k_exp.astype(mx.float32).transpose(0, 1, 3, 2)) * scale
            if mask is not None:
                scores = mx.where(mask, scores, -1e9)

            sinks = softmax_offset.reshape(1, num_heads, 1, 1).astype(mx.float32)
            sinks = mx.broadcast_to(sinks, (*scores.shape[:-1], 1))
            scores_with_sink = mx.concatenate([scores, sinks], axis=-1)
            weights = mx.softmax(scores_with_sink, axis=-1)[..., :-1].astype(v_4d.dtype)
            out = mx.matmul(weights, v_exp)
            mx.eval(out)
            return out

        if seq_q > 1 and total_kv > 2048:
            from llmrt.execution.tiled_attention import tiled_online_softmax_attention
            s_past = total_kv - seq_q
            out = tiled_online_softmax_attention(
                q_4d, k_4d, v_4d, scale=scale, is_causal=True, offset=s_past
            )
        else:
            out = mx.fast.scaled_dot_product_attention(q_4d, k_4d, v_4d, scale=scale, mask=mask)
        mx.eval(out)
        return out

    # Single-token decode with online softmax page-by-page
    num_kv_heads = pages[0].num_kv_heads
    group_ratio = num_heads // num_kv_heads
    orig_dtype = q.dtype

    running_m = None
    running_l = None
    running_out = None

    for p in pages:
        if p.k_device is None or p.v_device is None:
            raise PageTableError(f"Page {p.block_id} is not resident on device during attention")

        k_dev = p.k_device  # [num_kv_heads, B, head_dim]
        v_dev = p.v_device  # [num_kv_heads, B, head_dim]
        b_len = p.token_count

        # GQA broadcast: [1, num_kv_heads, B, D] -> [1, num_heads, B, D]
        if group_ratio > 1:
            k_exp = mx.repeat(k_dev[None, :, None, :, :], group_ratio, axis=2).reshape(1, num_heads, b_len, head_dim)
            v_exp = mx.repeat(v_dev[None, :, None, :, :], group_ratio, axis=2).reshape(1, num_heads, b_len, head_dim)
        else:
            k_exp = k_dev[None, ...]
            v_exp = v_dev[None, ...]

        # Scores for this page: [1, num_heads, 1, B]
        scores = mx.matmul(q_4d, k_exp.transpose(0, 1, 3, 2)) * scale
        # Accumulate statistics in float32 for numerical stability across page boundaries
        scores_f32 = scores.astype(mx.float32)
        m_j = mx.max(scores_f32, axis=-1, keepdims=True)  # [1, num_heads, 1, 1]
        p_j = mx.exp(scores_f32 - m_j)                     # [1, num_heads, 1, B]
        l_j = mx.sum(p_j, axis=-1, keepdims=True)         # [1, num_heads, 1, 1]
        out_j = mx.matmul(p_j.astype(orig_dtype), v_exp).astype(mx.float32)  # [1, num_heads, 1, head_dim]

        if running_m is None:
            running_m = m_j
            running_l = l_j
            running_out = out_j
        else:
            new_m = mx.maximum(running_m, m_j)
            alpha = mx.exp(running_m - new_m)
            beta = mx.exp(m_j - new_m)
            running_l = alpha * running_l + beta * l_j
            running_out = alpha * running_out + beta * out_j
            running_m = new_m

    assert running_out is not None and running_l is not None
    final_out = (running_out / running_l).astype(orig_dtype)
    mx.eval(final_out)
    return final_out

