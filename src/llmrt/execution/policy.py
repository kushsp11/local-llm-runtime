"""M15 — Runtime Execution Policy & Backend Selection.

Defines the architecture and policy for backend selection and runtime execution:
1. BackendMode:
   - PURE_MLX: Unwrapped MLX native execution path (closest to standard MLX-LM).
   - RUNTIME_MLX: Full runtime control plane (ExecutionPlanner, TensorDependencyPlanner,
     MemoryManager, DeviceMemoryManager, PrefetchEngine, KVResidencyManager) delegating
     tensor compute to MLX.
   - RUNTIME_MLX_METAL: Runtime control plane with selective Metal compute kernels
     dispatched only where empirical evidence demonstrates measurable advantage.

2. ExecutionPolicy:
   Decides:
   - Which compute backend to dispatch each operator to
   - When to trigger prefetching
   - When to enforce KV eviction / paging
   - When to use custom Metal vs compiled MLX
"""
from __future__ import annotations

from enum import Enum
import logging
from typing import Any

logger = logging.getLogger(__name__)


class BackendMode(str, Enum):
    PURE_MLX = "pure_mlx"
    RUNTIME_MLX = "runtime_mlx"
    RUNTIME_MLX_METAL = "runtime_mlx_metal"


class ExecutionPolicy:
    """Policy engine governing operator placement, backend selection, and residency enforcement."""

    def __init__(
        self,
        mode: BackendMode = BackendMode.RUNTIME_MLX,
        enable_metal_paged_attn: bool = False,
        enable_metal_prefill_attn: bool = False,
        metal_attn_min_context: int = 2048,
    ) -> None:
        self.mode = mode
        self.enable_metal_paged_attn = enable_metal_paged_attn
        self.enable_metal_prefill_attn = enable_metal_prefill_attn
        self.metal_attn_min_context = metal_attn_min_context
        self.decision_log: list[dict[str, Any]] = []

    def select_backend_for_operator(
        self,
        op_name: str,
        context_length: int = 1,
        is_prefill: bool = False,
        kv_resident_pressure: bool = False,
    ) -> str:
        """Select execution backend ('mlx' vs 'metal') for a given operator invocation.

        Policy rules:
        - If mode is PURE_MLX or RUNTIME_MLX -> always 'mlx'.
        - If mode is RUNTIME_MLX_METAL:
            - Standard GEMM (linear, matmul), RMSNorm, SwiGLU -> 'mlx' (MLX microkernels are optimal).
            - Single-token paged attention decode:
                if enable_metal_paged_attn and context_length >= metal_attn_min_context -> 'metal'
                else -> 'mlx'.
            - Chunked prefill attention:
                if enable_metal_prefill_attn and is_prefill -> 'metal'
                else -> 'mlx'.
        """
        if self.mode in (BackendMode.PURE_MLX, BackendMode.RUNTIME_MLX):
            decision = "mlx"
            reason = "pure_mlx_or_runtime_mlx_mode"
        elif self.mode == BackendMode.RUNTIME_MLX_METAL:
            if op_name in ("paged_attention", "attention_core"):
                if not is_prefill and self.enable_metal_paged_attn and context_length >= self.metal_attn_min_context:
                    decision = "metal"
                    reason = f"metal_paged_attention_decode_ctx_{context_length}"
                elif is_prefill and self.enable_metal_prefill_attn:
                    decision = "metal"
                    reason = "metal_prefill_attention_enabled"
                else:
                    decision = "mlx"
                    reason = "mlx_fast_sdpa_preferred"
            else:
                # GEMM, RMSNorm, SwiGLU, RoPE are optimal on MLX
                decision = "mlx"
                reason = f"mlx_optimal_for_{op_name}"
        else:
            decision = "mlx"
            reason = "default_fallback"

        event = {
            "op_name": op_name,
            "context_length": context_length,
            "is_prefill": is_prefill,
            "kv_pressure": kv_resident_pressure,
            "mode": self.mode.value,
            "selected_backend": decision,
            "reason": reason,
        }
        self.decision_log.append(event)
        return decision

    def should_prefetch_weights(self, upcoming_tensor: str, resident: bool) -> bool:
        """Determine whether weight prefetch should be dispatched."""
        if self.mode == BackendMode.PURE_MLX:
            return False
        return not resident

    def should_page_kv(self, current_kv_bytes: int, kv_budget_bytes: int | None) -> bool:
        """Determine whether KV paging/eviction is active."""
        if self.mode == BackendMode.PURE_MLX:
            return False
        if kv_budget_bytes is None:
            return False
        return current_kv_bytes >= kv_budget_bytes
