"""Transformer operator abstractions and execution primitives for decoder layers.

Defines:
- Operator protocol and concrete operations (RMSNorm, Linear, SiLU, ElementwiseMul, ResidualAdd)
- Explicit AttentionOperator boundary (with deterministic placeholder clearly marked)
- CPU reference implementation for mathematical verification
- Tracking of device operations vs CPU fallbacks
"""
from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

from llmrt.device.buffer import DeviceBackend, DeviceBuffer, DeviceMemoryError


class OperatorError(RuntimeError):
    """Raised when operator execution or validation fails."""
    pass


@runtime_checkable
class Operator(Protocol):
    """Device-agnostic operator abstraction."""

    @property
    def name(self) -> str:
        ...

    def forward(self, inputs: list[DeviceBuffer], backend: DeviceBackend, **kwargs: Any) -> DeviceBuffer:
        ...


class RMSNormOperator:
    """Computes Root Mean Square Layer Normalization:
    RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight
    """

    def __init__(self, eps: float = 1e-5) -> None:
        self.eps = eps

    @property
    def name(self) -> str:
        return "rmsnorm"

    def forward(self, inputs: list[DeviceBuffer], backend: DeviceBackend, **kwargs: Any) -> DeviceBuffer:
        if len(inputs) < 2:
            raise OperatorError("RMSNormOperator requires [hidden_states, weight]")
        kwargs_copy = dict(kwargs)
        eps = kwargs_copy.pop("eps", self.eps)
        return backend.execute_operation("rmsnorm", inputs, eps=eps, **kwargs_copy)


class LinearOperator:
    """Computes Linear projection:
    Y = X @ W.T (where W is [out_features, in_features])
    """

    @property
    def name(self) -> str:
        return "linear"

    def forward(self, inputs: list[DeviceBuffer], backend: DeviceBackend, **kwargs: Any) -> DeviceBuffer:
        if len(inputs) < 2:
            raise OperatorError("LinearOperator requires [hidden_states, weight]")
        return backend.execute_operation("linear", inputs, **kwargs)


class SiLUOperator:
    """Computes elementwise SiLU (Swish) activation:
    SiLU(x) = x * sigmoid(x)
    """

    @property
    def name(self) -> str:
        return "silu"

    def forward(self, inputs: list[DeviceBuffer], backend: DeviceBackend, **kwargs: Any) -> DeviceBuffer:
        if len(inputs) < 1:
            raise OperatorError("SiLUOperator requires at least 1 input buffer [x]")
        return backend.execute_operation("silu", inputs, **kwargs)


class ElementwiseMultiplyOperator:
    """Computes elementwise multiplication of two buffers:
    out = a * b
    """

    @property
    def name(self) -> str:
        return "elementwise_mul"

    def forward(self, inputs: list[DeviceBuffer], backend: DeviceBackend, **kwargs: Any) -> DeviceBuffer:
        if len(inputs) < 2:
            raise OperatorError("ElementwiseMultiplyOperator requires 2 input buffers [a, b]")
        return backend.execute_operation("elementwise_mul", inputs, **kwargs)


class ResidualAddOperator:
    """Computes residual addition of two tensors:
    out = a + b
    """

    @property
    def name(self) -> str:
        return "vector_add"

    def forward(self, inputs: list[DeviceBuffer], backend: DeviceBackend, **kwargs: Any) -> DeviceBuffer:
        if len(inputs) < 2:
            raise OperatorError("ResidualAddOperator requires 2 input buffers [a, b]")
        return backend.execute_operation("vector_add", inputs, **kwargs)


class AttentionOperator:
    """Multi-Head Self-Attention Operator with Rotary Position Embeddings (RoPE).

    Supports:
    - M4B Real Self-Attention (is_placeholder=False):
      1. Reshape Q, K, V to [seq_len, num_heads, head_dim]
      2. Apply RoPE to Q and K
      3. Compute scaled dot-product attention: Q @ K.T / sqrt(head_dim)
      4. Apply causal masking (j > i -> -inf)
      5. Stable softmax
      6. Attention weights @ V -> context
      7. Reshape to [seq_len, hidden_dim]
    - M4A Placeholder Boundary (is_placeholder=True):
      Returns V directly for backwards compatibility and ablation.
    """

    def __init__(
        self,
        is_placeholder: bool = True,
        num_heads: int = 1,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        theta: float = 10000.0,
        traditional: bool = True,
    ) -> None:
        self.is_placeholder = is_placeholder
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = head_dim
        self.theta = theta
        self.traditional = traditional

    @property
    def name(self) -> str:
        return "attention_boundary" if self.is_placeholder else "attention_operator"

    def forward(
        self,
        q_buf: DeviceBuffer,
        k_buf: DeviceBuffer,
        v_buf: DeviceBuffer,
        backend: DeviceBackend,
        **kwargs: Any,
    ) -> DeviceBuffer:
        """Forward pass through the attention operator."""
        if self.is_placeholder or kwargs.get("is_placeholder", False):
            return v_buf

        num_heads = kwargs.get("num_heads", self.num_heads)
        num_kv_heads = kwargs.get("num_kv_heads", self.num_kv_heads)
        head_dim = kwargs.get("head_dim", self.head_dim)
        theta = kwargs.get("theta", self.theta)
        traditional = kwargs.get("traditional", self.traditional)

        # In SimulatedDeviceBackend or fallback
        if not hasattr(backend, "_mx"):
            return backend.execute_operation(
                "attention_core",
                [q_buf, k_buf, v_buf],
                output_name=kwargs.get("output_name", "attention_context"),
                **kwargs,
            )

        import mlx.core as mx

        q = q_buf.device_handle
        k = k_buf.device_handle
        v = v_buf.device_handle

        seq_len, q_hidden_size = q.shape
        _, k_hidden_size = k.shape
        if head_dim is None:
            if q_hidden_size % num_heads != 0:
                raise OperatorError(f"hidden_size ({q_hidden_size}) must be divisible by num_heads ({num_heads})")
            head_dim = q_hidden_size // num_heads

        if q_hidden_size != num_heads * head_dim:
            raise OperatorError(
                f"Dimension mismatch: q_hidden_size ({q_hidden_size}) != num_heads ({num_heads}) * head_dim ({head_dim})"
            )
        if k_hidden_size != num_kv_heads * head_dim:
            raise OperatorError(
                f"Dimension mismatch: k_hidden_size ({k_hidden_size}) != num_kv_heads ({num_kv_heads}) * head_dim ({head_dim})"
            )

        # Reshape to [seq_len, num_heads, head_dim] for Q and [seq_len, num_kv_heads, head_dim] for K, V
        q_heads = q.reshape((seq_len, num_heads, head_dim))
        k_heads = k.reshape((seq_len, num_kv_heads, head_dim))
        v_heads = v.reshape((seq_len, num_kv_heads, head_dim))

        q_heads_buf = DeviceBuffer(
            tensor_name=f"{q_buf.tensor_name}_reshaped",
            size_bytes=q_buf.size_bytes,
            data=q_heads,
            is_resident=True,
            device_handle=q_heads,
        )
        k_heads_buf = DeviceBuffer(
            tensor_name=f"{k_buf.tensor_name}_reshaped",
            size_bytes=k_buf.size_bytes,
            data=k_heads,
            is_resident=True,
            device_handle=k_heads,
        )
        v_heads_buf = DeviceBuffer(
            tensor_name=f"{v_buf.tensor_name}_reshaped",
            size_bytes=v_buf.size_bytes,
            data=v_heads,
            is_resident=True,
            device_handle=v_heads,
        )

        # 1. Apply RoPE on device backend
        q_rot_buf = backend.execute_operation(
            "rope",
            [q_heads_buf],
            theta=theta,
            traditional=traditional,
            output_name=f"{q_buf.tensor_name}_rope",
        )
        k_rot_buf = backend.execute_operation(
            "rope",
            [k_heads_buf],
            theta=theta,
            traditional=traditional,
            output_name=f"{k_buf.tensor_name}_rope",
        )

        # 2. Scaled Dot-Product Attention with causal mask & stable softmax
        out_buf = backend.execute_operation(
            "attention_core",
            [q_rot_buf, k_rot_buf, v_heads_buf],
            output_name=kwargs.get("output_name", "attention_context"),
        )
        return out_buf


# =========================================================================
# CPU Reference Implementations (exclusively for mathematical verification)
# =========================================================================

class CPUReferenceMath:
    """Pure CPU / Python reference implementation used solely for verification against golden outputs."""

    @staticmethod
    def rmsnorm(x: list[list[float]], weight: list[float], eps: float = 1e-5) -> list[list[float]]:
        out: list[list[float]] = []
        dim = len(weight)
        for row in x:
            mean_sq = sum(v * v for v in row) / dim
            scale = 1.0 / math.sqrt(mean_sq + eps)
            out.append([row[i] * scale * weight[i] for i in range(dim)])
        return out

    @staticmethod
    def linear(x: list[list[float]], weight: list[list[float]]) -> list[list[float]]:
        # x: [seq_len, in_dim], weight: [out_dim, in_dim]
        # Y = x @ weight.T -> [seq_len, out_dim]
        out: list[list[float]] = []
        out_dim = len(weight)
        in_dim = len(weight[0])
        for row in x:
            out_row = []
            for o in range(out_dim):
                dot = sum(row[i] * weight[o][i] for i in range(in_dim))
                out_row.append(dot)
            out.append(out_row)
        return out

    @staticmethod
    def silu(x: list[list[float]]) -> list[list[float]]:
        return [[val / (1.0 + math.exp(-val)) for val in row] for row in x]

    @staticmethod
    def elementwise_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        return [[a[r][c] * b[r][c] for c in range(len(a[0]))] for r in range(len(a))]

    @staticmethod
    def add(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        return [[a[r][c] + b[r][c] for c in range(len(a[0]))] for r in range(len(a))]

    @staticmethod
    def apply_rope(
        x: list[list[list[float]]],
        theta: float = 10000.0,
    ) -> list[list[list[float]]]:
        """Apply Rotary Position Embeddings (RoPE) to tensor of shape [seq_len, num_heads, head_dim]."""
        seq_len = len(x)
        num_heads = len(x[0])
        head_dim = len(x[0][0])
        out = [[[0.0] * head_dim for _ in range(num_heads)] for _ in range(seq_len)]
        for pos in range(seq_len):
            for h in range(num_heads):
                for i in range(0, head_dim, 2):
                    idx = i // 2
                    freq = 1.0 / (theta ** (2.0 * idx / head_dim))
                    angle = pos * freq
                    cos_a = math.cos(angle)
                    sin_a = math.sin(angle)
                    x0 = x[pos][h][i]
                    x1 = x[pos][h][i + 1]
                    out[pos][h][i] = x0 * cos_a - x1 * sin_a
                    out[pos][h][i + 1] = x0 * sin_a + x1 * cos_a
        return out

    @classmethod
    def attention(
        cls,
        q: list[list[float]],
        k: list[list[float]],
        v: list[list[float]],
        num_heads: int,
        theta: float = 10000.0,
    ) -> list[list[float]]:
        """Compute multi-head scaled dot-product attention with RoPE and causal mask on CPU.

        q, k, v are [seq_len, hidden_size].
        Returns [seq_len, hidden_size].
        """
        seq_len = len(q)
        hidden_size = len(q[0])
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")
        head_dim = hidden_size // num_heads

        # Reshape to [seq_len, num_heads, head_dim]
        q_heads = [[[q[s][h * head_dim + d] for d in range(head_dim)] for h in range(num_heads)] for s in range(seq_len)]
        k_heads = [[[k[s][h * head_dim + d] for d in range(head_dim)] for h in range(num_heads)] for s in range(seq_len)]
        v_heads = [[[v[s][h * head_dim + d] for d in range(head_dim)] for h in range(num_heads)] for s in range(seq_len)]

        # Apply RoPE to Q and K
        q_rot = cls.apply_rope(q_heads, theta=theta)
        k_rot = cls.apply_rope(k_heads, theta=theta)

        scale = 1.0 / math.sqrt(head_dim)
        context_heads = [[[0.0] * head_dim for _ in range(num_heads)] for _ in range(seq_len)]

        # Scaled dot-product attention per head
        for h in range(num_heads):
            for i in range(seq_len):
                # Compute raw scores for row i
                scores = []
                for j in range(seq_len):
                    if j > i:
                        scores.append(-1e9)
                    else:
                        dot = sum(q_rot[i][h][d] * k_rot[j][h][d] for d in range(head_dim))
                        scores.append(dot * scale)

                # Numerically stable softmax
                max_s = max(scores)
                exp_s = [math.exp(s - max_s) for s in scores]
                sum_exp = sum(exp_s)
                weights = [e / sum_exp for e in exp_s]

                # Attention weights @ V
                for d in range(head_dim):
                    c_val = sum(weights[j] * v_heads[j][h][d] for j in range(seq_len))
                    context_heads[i][h][d] = c_val

        # Concatenate heads back to [seq_len, hidden_size]
        context = []
        for s in range(seq_len):
            row = []
            for h in range(num_heads):
                row.extend(context_heads[s][h])
            context.append(row)
        return context

    @classmethod
    def decoder_layer(
        cls,
        x: list[list[float]],
        weights: dict[str, Any],
        eps: float = 1e-5,
        num_heads: int = 1,
        theta: float = 10000.0,
        is_placeholder: bool = True,
    ) -> list[list[float]]:
        """Compute complete LLaMA decoder layer on CPU for reference comparison.

        Weights required:
        - input_layernorm
        - q_proj, k_proj, v_proj, o_proj
        - post_attention_layernorm
        - gate_proj, up_proj, down_proj
        """
        # 1. Input LayerNorm
        normed_1 = cls.rmsnorm(x, weights["input_layernorm"], eps=eps)

        # 2. Q, K, V Projections
        q = cls.linear(normed_1, weights["q_proj"])
        k = cls.linear(normed_1, weights["k_proj"])
        v = cls.linear(normed_1, weights["v_proj"])

        # 3. Attention boundary (placeholder or real attention)
        if is_placeholder:
            attn_context = v
        else:
            attn_context = cls.attention(q, k, v, num_heads=num_heads, theta=theta)

        # 4. O Projection
        attn_out = cls.linear(attn_context, weights["o_proj"])

        # 5. Residual 1: x + attn_out
        residual_1 = cls.add(x, attn_out)

        # 6. Post Attention LayerNorm
        normed_2 = cls.rmsnorm(residual_1, weights["post_attention_layernorm"], eps=eps)

        # 7. MLP Block:
        # gate = gate_proj(normed_2)
        # up   = up_proj(normed_2)
        # hidden = SiLU(gate) * up
        # mlp_out = down_proj(hidden)
        gate = cls.linear(normed_2, weights["gate_proj"])
        up = cls.linear(normed_2, weights["up_proj"])
        silu_gate = cls.silu(gate)
        hidden = cls.elementwise_mul(silu_gate, up)
        mlp_out = cls.linear(hidden, weights["down_proj"])

        # 8. Residual 2: residual_1 + mlp_out
        out = cls.add(residual_1, mlp_out)
        return out

    @classmethod
    def embedding(cls, token_ids: list[int], weight: list[list[float]]) -> list[list[float]]:
        """Look up token embeddings on CPU.

        Parameters
        ----------
        token_ids : list[int]
            Token IDs of length [seq_len].
        weight : list[list[float]]
            Embedding matrix [vocab_size, hidden_dim].

        Returns
        -------
        list[list[float]]
            Embedding representations of shape [seq_len, hidden_dim].
        """
        vocab_size = len(weight)
        for tid in token_ids:
            if tid < 0 or tid >= vocab_size:
                raise ValueError(f"Token ID {tid} out of vocabulary bounds [0, {vocab_size - 1}]")
        return [list(weight[tid]) for tid in token_ids]

    @classmethod
    def lm_head(cls, x: list[list[float]], weight: list[list[float]]) -> list[list[float]]:
        """Compute LM Head projection on CPU: logits = x @ weight.T

        Parameters
        ----------
        x : list[list[float]]
            Hidden states [seq_len, hidden_dim].
        weight : list[list[float]]
            LM head weights [vocab_size, hidden_dim].

        Returns
        -------
        list[list[float]]
            Logits of shape [seq_len, vocab_size].
        """
        return cls.linear(x, weight)

    @classmethod
    def causal_lm(
        cls,
        token_ids: list[int],
        weights: dict[str, Any],
        num_layers: int,
        num_heads: int,
        eps: float = 1e-5,
        theta: float = 10000.0,
    ) -> list[list[float]]:
        """Compute complete causal language model forward pass on CPU.

        Parameters
        ----------
        token_ids : list[int]
        weights : dict[str, Any]
            Must contain:
              "embed_tokens": [vocab_size, hidden_dim]
              "layers": list of layer weight dicts for 0..num_layers-1
              "norm": [hidden_dim]
              "lm_head": [vocab_size, hidden_dim]
        num_layers : int
        num_heads : int
        eps : float
        theta : float

        Returns
        -------
        list[list[float]]
            Logits of shape [seq_len, vocab_size].
        """
        # 1. Embedding
        h = cls.embedding(token_ids, weights["embed_tokens"])

        # 2. Multi-layer decoder pass
        for L in range(num_layers):
            layer_w = weights["layers"][L]
            h = cls.decoder_layer(
                h, layer_w, eps=eps, num_heads=num_heads, theta=theta, is_placeholder=False
            )

        # 3. Final RMSNorm
        normed = cls.rmsnorm(h, weights["norm"], eps=eps)

        # 4. LM Head projection
        logits = cls.lm_head(normed, weights["lm_head"])
        return logits

    @classmethod
    def generate_greedy(
        cls,
        prompt_token_ids: list[int],
        weights: dict[str, Any],
        num_layers: int,
        num_heads: int,
        max_new_tokens: int,
        eos_token_id: int = 1,
        eps: float = 1e-5,
        theta: float = 10000.0,
    ) -> list[int]:
        """Generate tokens greedily using pure CPU reference mathematics.

        Parameters
        ----------
        prompt_token_ids : list[int]
        weights : dict[str, Any]
        num_layers : int
        num_heads : int
        max_new_tokens : int
        eos_token_id : int

        Returns
        -------
        list[int]
            Generated token IDs (excluding prompt).
        """
        if max_new_tokens <= 0:
            return []

        current_ids = list(prompt_token_ids)
        generated_ids: list[int] = []

        for _ in range(max_new_tokens):
            logits = cls.causal_lm(
                current_ids, weights, num_layers=num_layers, num_heads=num_heads,
                eps=eps, theta=theta,
            )
            last_logits = logits[-1]
            # Deterministic argmax
            next_token = max(range(len(last_logits)), key=lambda i: last_logits[i])
            generated_ids.append(next_token)
            if next_token == eos_token_id:
                break
            current_ids.append(next_token)

        return generated_ids


