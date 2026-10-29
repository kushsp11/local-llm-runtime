"""Sparse Mixture-of-Experts (MoE) Architecture & Router-Guided Expert Execution (Milestone M20).

Implements:
- MoEConfig: Architecture parameters for sparse routing (num_experts, top_k, hidden_dim, intermediate_dim)
- MoERouter: Gating router computing routing logits, top-k expert selection, and softmax weights
- ExpertSlice: Fine-grained representation of a single expert's SwiGLU MLP (gate_proj, up_proj, down_proj)
- SparseMoEBlock: Forward execution coordinating routing, demand-paged expert evaluation, and weighted combination
- Full compatibility with unquantized FP16/FP32 and M19 INT4 QuantizedWeight representations
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence

from llmrt.device.buffer import DeviceBuffer
from llmrt.models.quantization import QuantizedWeight, quantized_linear


@dataclass
class MoEConfig:
    """Configuration parameters for a Sparse Mixture-of-Experts layer."""
    hidden_dim: int
    intermediate_dim: int
    num_experts: int = 8
    top_k: int = 2
    norm_topk_prob: bool = True
    router_bias: bool = False
    scoring_func: str = "softmax"  # 'softmax' or 'sigmoid'

    @property
    def sparse_ratio(self) -> float:
        """Fraction of experts evaluated per token (e.g. 2/8 = 0.25)."""
        return self.top_k / float(self.num_experts)

    @property
    def bandwidth_savings(self) -> float:
        """Percentage reduction in memory traffic vs dense monolithic FFN (e.g. 75%)."""
        return (1.0 - self.sparse_ratio) * 100.0


@dataclass
class RoutingDecision:
    """Output of router evaluation for an input hidden state."""
    selected_experts: list[int]          # Indices of top-k experts (length top_k)
    weights: list[float]                 # Normalized softmax weights summing to 1.0
    router_logits: Any = None            # Raw logits before top-k selection
    evaluation_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_experts": self.selected_experts,
            "weights": [round(w, 4) for w in self.weights],
            "evaluation_time_ms": round(self.evaluation_time_ms, 3),
        }


class MoERouter:
    """Resident gating router selecting top-k experts for each token."""

    def __init__(self, config: MoEConfig) -> None:
        self.config = config

    def route(
        self,
        hidden_state: Any,
        gate_weight: Any,
    ) -> RoutingDecision:
        """Evaluate router and select top-k experts.

        Parameters
        ----------
        hidden_state : mx.array of shape [seq_len, hidden_dim] or [1, hidden_dim]
        gate_weight : mx.array or DeviceBuffer of shape [num_experts, hidden_dim]

        Returns
        -------
        RoutingDecision with selected expert indices and normalized softmax weights.
        """
        import mlx.core as mx

        t0 = time.perf_counter()
        w = gate_weight.device_handle if hasattr(gate_weight, "device_handle") else gate_weight

        # Linear projection: [1, hidden_dim] @ [hidden_dim, num_experts] -> [1, num_experts]
        if hasattr(w, "scales"):  # QuantizedWeight
            w_arr = w.weight
            if hasattr(w_arr, "dtype") and w_arr.dtype == mx.uint8:
                w_arr = w_arr.view(mx.uint32)
                mx.eval(w_arr)
            scales = w.scales
            biases = w.biases
            if biases is not None and scales is not None and hasattr(biases, "shape") and hasattr(scales, "shape"):
                if biases.shape != scales.shape:
                    if biases.ndim == 1 and biases.shape[0] == scales.shape[0]:
                        biases = mx.broadcast_to(biases[:, None], scales.shape)
                    else:
                        biases = None
            logits = mx.quantized_matmul(
                hidden_state,
                w_arr,
                scales=scales,
                biases=biases,
                transpose=True,
                group_size=w.group_size,
                bits=w.bits,
            )
        else:
            logits = mx.matmul(hidden_state, w.T)

        mx.eval(logits)

        # Extract last token logits as 1D array
        if len(logits.shape) == 2:
            logits_1d = logits[-1]
        else:
            logits_1d = logits

        logits_list = logits_1d.tolist()

        # Deterministic top-k selection
        indexed_logits = list(enumerate(logits_list))
        indexed_logits.sort(key=lambda x: x[1], reverse=True)
        topk_items = indexed_logits[: self.config.top_k]

        selected_indices = [idx for idx, _ in topk_items]
        selected_raw_scores = [score for _, score in topk_items]

        scoring_func = getattr(self.config, "scoring_func", "softmax") or "softmax"
        if scoring_func == "sigmoid":
            def _sigmoid(x: float) -> float:
                if x >= 0:
                    return 1.0 / (1.0 + math.exp(-x))
                else:
                    z = math.exp(x)
                    return z / (1.0 + z)

            sig_scores = [_sigmoid(s) for s in selected_raw_scores]
            sum_sig = sum(sig_scores)
            if self.config.norm_topk_prob and sum_sig > 0:
                weights = [s / sum_sig for s in sig_scores]
            else:
                weights = sig_scores
        else:
            # Numerically stable softmax over top-k scores
            max_score = max(selected_raw_scores)
            exp_scores = [math.exp(s - max_score) for s in selected_raw_scores]
            sum_exp = sum(exp_scores)
            if self.config.norm_topk_prob and sum_exp > 0:
                weights = [s / sum_exp for s in exp_scores]
            else:
                weights = [1.0 / self.config.top_k] * self.config.top_k

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return RoutingDecision(
            selected_experts=selected_indices,
            weights=weights,
            router_logits=logits,
            evaluation_time_ms=elapsed_ms,
        )


@dataclass
class ExpertSlice:
    """Encapsulates weights for a single expert FFN slice."""
    expert_idx: int
    gate_proj: Any
    up_proj: Any
    down_proj: Any
    is_quantized: bool = False
    nbytes: int = 0

    def compute(self, x: Any) -> Any:
        """Execute SwiGLU forward pass for this expert:

        out = (SiLU(x @ gate.T) * (x @ up.T)) @ down.T
        """
        import mlx.core as mx

        def _proj(inp: Any, w: Any) -> Any:
            qw = getattr(w, "quant_weight", None)
            handle = qw or (w.device_handle if hasattr(w, "device_handle") else w)
            if hasattr(handle, "scales"):
                w_arr = handle.weight
                if hasattr(w_arr, "dtype") and w_arr.dtype == mx.uint8:
                    w_arr = w_arr.view(mx.uint32)
                scales = handle.scales
                biases = getattr(handle, "biases", None)
                mode = getattr(handle, "mode", "affine")
                if mode == "mxfp4":
                    biases = None
                elif biases is not None and scales is not None and hasattr(biases, "shape") and hasattr(scales, "shape"):
                    if biases.shape != scales.shape:
                        if biases.ndim == 1 and biases.shape[0] == scales.shape[0]:
                            biases = mx.broadcast_to(biases[:, None], scales.shape)
                        else:
                            biases = None
                kwargs: dict[str, Any] = {
                    "group_size": getattr(handle, "group_size", 64),
                    "bits": getattr(handle, "bits", 4),
                }
                if mode:
                    kwargs["mode"] = mode
                res = mx.quantized_matmul(
                    inp,
                    w_arr,
                    scales=scales,
                    biases=biases,
                    transpose=True,
                    **kwargs,
                )
                add_b = getattr(handle, "additive_bias", None)
                if add_b is not None:
                    res = res + add_b
                return res
            return mx.matmul(inp, handle.T)

        g = _proj(x, self.gate_proj)
        u = _proj(x, self.up_proj)
        h = (g * mx.sigmoid(g)) * u
        out = _proj(h, self.down_proj)
        return out


class SparseMoEBlock:
    """Sparse MoE block coordinating routing, demand-paged expert execution, and output blending."""

    def __init__(self, config: MoEConfig) -> None:
        self.config = config
        self.router = MoERouter(config)
        self.telemetry = {
            "total_tokens_routed": 0,
            "expert_selection_counts": {e: 0 for e in range(config.num_experts)},
            "total_routing_time_ms": 0.0,
            "total_expert_compute_time_ms": 0.0,
            "experts_loaded_count": 0,
            "experts_skipped_count": 0,
        }

    def forward(
        self,
        x: Any,
        gate_weight: Any,
        expert_fetcher: Any,  # Callable[[int], ExpertSlice]
    ) -> tuple[Any, RoutingDecision]:
        """Execute sparse MoE block.

        Parameters
        ----------
        x : Normalized hidden states [seq_len, hidden_dim]
        gate_weight : Router weight matrix [num_experts, hidden_dim]
        expert_fetcher : Callable returning ExpertSlice for requested expert index

        Returns
        -------
        (combined_output, routing_decision)
        """
        import mlx.core as mx

        # Handle batched multi-token chunk prefill (route each token individually to its own top-k experts)
        if hasattr(x, "ndim") and x.ndim == 2 and x.shape[0] > 1:
            seq_len = x.shape[0]
            token_outs = []
            last_dec = None
            for i in range(seq_len):
                xi = x[i : i + 1, :]
                decision = self.router.route(xi, gate_weight)
                accum_out = None
                for expert_idx, weight in zip(decision.selected_experts, decision.weights):
                    expert_slice: ExpertSlice = expert_fetcher(expert_idx)
                    expert_out = expert_slice.compute(xi)
                    weighted_out = expert_out * weight
                    accum_out = weighted_out if accum_out is None else accum_out + weighted_out
                token_outs.append(accum_out)
                last_dec = decision
            combined = mx.concatenate(token_outs, axis=0)
            mx.eval(combined)
            return combined, last_dec

        # 1. Evaluate Router
        decision = self.router.route(x, gate_weight)
        self.telemetry["total_tokens_routed"] += 1
        self.telemetry["total_routing_time_ms"] += decision.evaluation_time_ms

        t0_comp = time.perf_counter()
        accum_out = None

        # 2. Demand-page and evaluate ONLY the selected top-k experts
        for expert_idx, weight in zip(decision.selected_experts, decision.weights):
            self.telemetry["expert_selection_counts"][expert_idx] += 1
            self.telemetry["experts_loaded_count"] += 1

            # Fetch on demand
            expert_slice: ExpertSlice = expert_fetcher(expert_idx)

            # Compute expert SwiGLU output
            expert_out = expert_slice.compute(x)

            # Weighted accumulation
            weighted_out = expert_out * weight
            if accum_out is None:
                accum_out = weighted_out
            else:
                accum_out = accum_out + weighted_out

        # Track skipped experts (bandwidth saved)
        skipped = self.config.num_experts - self.config.top_k
        self.telemetry["experts_skipped_count"] += skipped

        try:
            mx.eval(accum_out)
        except RuntimeError as e:
            if "Stream" in str(e):
                try:
                    if hasattr(mx, "synchronize"):
                        mx.synchronize()
                    mx.eval(accum_out)
                except Exception:
                    pass
            else:
                raise

        return accum_out, decision
