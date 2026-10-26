"""Real Transformer Decoder Layer execution pipeline for M4A.

Implements single-layer decoder execution:
Input Hidden States
    ↓
RMSNorm (input_layernorm)
    ↓
Q, K, V Linear Projections
    ↓
AttentionOperator boundary (M4A placeholder: context = V)
    ↓
Output Linear Projection (o_proj)
    ↓
Residual Addition (x + attn_out)
    ↓
RMSNorm (post_attention_layernorm)
    ↓
MLP:
    gate = gate_proj(x)
    up   = up_proj(x)
    hidden = SiLU(gate) * up
    mlp_out = down_proj(hidden)
    ↓
Residual Addition (residual_1 + mlp_out)
    ↓
Layer Output

Enforces:
- Weight retrieval through MemoryManager (AsyncTensorStore -> RAM -> DeviceCache)
- Real MLX execution on AppleSiliconDeviceBackend (or SimulatedDeviceBackend fallback)
- Safe tensor materialization from metadata & raw storage bytes
- Pinning protection during active operator computation
- Zero CPU fallback when device backend is executing
"""
from __future__ import annotations

import logging
import time
from typing import Any

from llmrt.device.buffer import DeviceBackend, DeviceBuffer
from llmrt.execution.operators import (
    AttentionOperator,
    ElementwiseMultiplyOperator,
    LinearOperator,
    OperatorError,
    ResidualAddOperator,
    RMSNormOperator,
    SiLUOperator,
)
from llmrt.memory.manager import MemoryManager
from llmrt.models.manifest import ModelManifest, TensorMetadata
from llmrt.models.materializer import TensorMaterializer

logger = logging.getLogger(__name__)


class DecoderLayer:
    """Executes a single transformer decoder layer using weights from the runtime memory hierarchy."""

    def __init__(
        self,
        layer_idx: int,
        manifest: ModelManifest,
        memory_manager: MemoryManager,
        eps: float = 1e-5,
        is_placeholder_attention: bool = True,
        num_heads: int | None = None,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        theta: float = 10000.0,
        rope_traditional: bool | None = None,
    ) -> None:
        self.layer_idx = layer_idx
        self.manifest = manifest
        self.memory_manager = memory_manager
        self.eps = eps
        self.is_placeholder_attention = is_placeholder_attention

        # Infer num_heads and head_dim from manifest config or arguments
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
                raise OperatorError(f"hidden_size ({cfg_hidden}) is not divisible by num_heads ({self.num_heads})")
            self.head_dim = cfg_hidden // self.num_heads
        else:
            self.head_dim = None

        self.theta = theta

        # Build tensor map for this layer: name -> TensorMetadata
        self.tensor_meta: dict[str, TensorMetadata] = {
            t.name: t for t in manifest.tensors
        }

        # Operators
        self.op_rmsnorm = RMSNormOperator(eps=eps)
        self.op_linear = LinearOperator()
        self.op_silu = SiLUOperator()
        self.op_mul = ElementwiseMultiplyOperator()
        self.op_add = ResidualAddOperator()
        self.op_attention = AttentionOperator(
            is_placeholder=is_placeholder_attention,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            theta=self.theta,
            traditional=self.rope_traditional,
        )

        # Operational telemetry
        self.device_op_count = 0
        self.cpu_fallback_count = 0

    def _get_weight_buffer(self, sub_name: str) -> DeviceBuffer:
        """Retrieve and materialize a layer weight tensor onto device memory."""
        tensor_name = f"model.layers.{self.layer_idx}.{sub_name}"
        meta = self.tensor_meta.get(tensor_name)
        if meta is None:
            raise OperatorError(f"Weight tensor '{tensor_name}' not found in manifest")

        # Pull buffer through MemoryManager hierarchy
        buf = self.memory_manager.get_device_buffer(tensor_name)

        # Ensure buffer has shaped MLX array
        backend = self.memory_manager.device.backend if self.memory_manager.device else None
        if hasattr(backend, "_mx") and backend is not None:
            import mlx.core as mx
            if not isinstance(buf.device_handle, mx.array) or buf.device_handle.shape != meta.shape:
                raw_bytes = self.memory_manager.get(meta)
                mlx_arr = TensorMaterializer.to_mlx_array(meta, raw_bytes)
                buf.device_handle = mlx_arr
                buf.data = mlx_arr
        return buf

    def forward(
        self,
        x_buf: DeviceBuffer,
        backend: DeviceBackend,
    ) -> DeviceBuffer:
        """Forward pass of the transformer decoder layer.

        Args:
            x_buf: DeviceBuffer containing input hidden states [seq_len, hidden_dim]
            backend: Concrete DeviceBackend (e.g. AppleSiliconDeviceBackend)

        Returns:
            DeviceBuffer containing transformed output hidden states [seq_len, hidden_dim]
        """
        pfx = f"model.layers.{self.layer_idx}"
        dev_mgr = self.memory_manager.device

        # Pin input buffer
        if dev_mgr is not None and dev_mgr.is_resident(x_buf.tensor_name):
            dev_mgr.pin_buffer(x_buf.tensor_name)

        try:
            # -------------------------------------------------------------
            # 1. Input LayerNorm
            # -------------------------------------------------------------
            in_ln_w = self._get_weight_buffer("input_layernorm.weight")
            if dev_mgr:
                dev_mgr.pin_buffer(in_ln_w.tensor_name)
            try:
                normed_attn = self.op_rmsnorm.forward(
                    [x_buf, in_ln_w], backend, output_name=f"layer_{self.layer_idx}_normed_attn"
                )
                self.device_op_count += 1
            finally:
                if dev_mgr:
                    dev_mgr.unpin_buffer(in_ln_w.tensor_name)

            # -------------------------------------------------------------
            # 2. Q, K, V Projections
            # -------------------------------------------------------------
            q_w = self._get_weight_buffer("self_attn.q_proj.weight")
            k_w = self._get_weight_buffer("self_attn.k_proj.weight")
            v_w = self._get_weight_buffer("self_attn.v_proj.weight")

            if dev_mgr:
                dev_mgr.pin_buffer(q_w.tensor_name)
                dev_mgr.pin_buffer(k_w.tensor_name)
                dev_mgr.pin_buffer(v_w.tensor_name)
            try:
                q_buf = self.op_linear.forward([normed_attn, q_w], backend, output_name=f"layer_{self.layer_idx}_q")
                k_buf = self.op_linear.forward([normed_attn, k_w], backend, output_name=f"layer_{self.layer_idx}_k")
                v_buf = self.op_linear.forward([normed_attn, v_w], backend, output_name=f"layer_{self.layer_idx}_v")
                self.device_op_count += 3
            finally:
                if dev_mgr:
                    dev_mgr.unpin_buffer(q_w.tensor_name)
                    dev_mgr.unpin_buffer(k_w.tensor_name)
                    dev_mgr.unpin_buffer(v_w.tensor_name)

            # -------------------------------------------------------------
            # 3. Attention Boundary / Real SDPA & RoPE
            # -------------------------------------------------------------
            # Pin intermediate Q, K, V buffers during attention computation
            if dev_mgr:
                if dev_mgr.is_resident(q_buf.tensor_name):
                    dev_mgr.pin_buffer(q_buf.tensor_name)
                if dev_mgr.is_resident(k_buf.tensor_name):
                    dev_mgr.pin_buffer(k_buf.tensor_name)
                if dev_mgr.is_resident(v_buf.tensor_name):
                    dev_mgr.pin_buffer(v_buf.tensor_name)
            try:
                attn_context = self.op_attention.forward(q_buf, k_buf, v_buf, backend)
                if not self.is_placeholder_attention and hasattr(backend, "_mx"):
                    # 2 RoPE ops (Q, K) + 1 attention_core op = 3 device ops
                    self.device_op_count += 3
            finally:
                if dev_mgr:
                    if dev_mgr.is_resident(q_buf.tensor_name):
                        dev_mgr.unpin_buffer(q_buf.tensor_name)
                    if dev_mgr.is_resident(k_buf.tensor_name):
                        dev_mgr.unpin_buffer(k_buf.tensor_name)
                    if dev_mgr.is_resident(v_buf.tensor_name):
                        dev_mgr.unpin_buffer(v_buf.tensor_name)

            # -------------------------------------------------------------
            # 4. Output Projection (o_proj)
            # -------------------------------------------------------------
            o_w = self._get_weight_buffer("self_attn.o_proj.weight")
            if dev_mgr:
                dev_mgr.pin_buffer(o_w.tensor_name)
            try:
                attn_out = self.op_linear.forward([attn_context, o_w], backend, output_name=f"layer_{self.layer_idx}_attn_out")
                self.device_op_count += 1
            finally:
                if dev_mgr:
                    dev_mgr.unpin_buffer(o_w.tensor_name)

            # -------------------------------------------------------------
            # 5. Residual 1: x + attn_out
            # -------------------------------------------------------------
            residual_1 = self.op_add.forward([x_buf, attn_out], backend, output_name=f"layer_{self.layer_idx}_res1")
            self.device_op_count += 1

            # -------------------------------------------------------------
            # 6. Post Attention LayerNorm
            # -------------------------------------------------------------
            post_ln_w = self._get_weight_buffer("post_attention_layernorm.weight")
            if dev_mgr:
                dev_mgr.pin_buffer(post_ln_w.tensor_name)
            try:
                normed_mlp = self.op_rmsnorm.forward(
                    [residual_1, post_ln_w], backend, output_name=f"layer_{self.layer_idx}_normed_mlp"
                )
                self.device_op_count += 1
            finally:
                if dev_mgr:
                    dev_mgr.unpin_buffer(post_ln_w.tensor_name)

            # -------------------------------------------------------------
            # 7. MLP Block:
            #    gate = gate_proj(normed_mlp)
            #    up   = up_proj(normed_mlp)
            #    act_gate = SiLU(gate)
            #    hidden = act_gate * up
            #    mlp_out = down_proj(hidden)
            # -------------------------------------------------------------
            gate_w = self._get_weight_buffer("mlp.gate_proj.weight")
            up_w = self._get_weight_buffer("mlp.up_proj.weight")

            if dev_mgr:
                dev_mgr.pin_buffer(gate_w.tensor_name)
                dev_mgr.pin_buffer(up_w.tensor_name)
            try:
                gate_buf = self.op_linear.forward([normed_mlp, gate_w], backend, output_name=f"layer_{self.layer_idx}_gate")
                up_buf = self.op_linear.forward([normed_mlp, up_w], backend, output_name=f"layer_{self.layer_idx}_up")
                self.device_op_count += 2
            finally:
                if dev_mgr:
                    dev_mgr.unpin_buffer(gate_w.tensor_name)
                    dev_mgr.unpin_buffer(up_w.tensor_name)

            silu_gate = self.op_silu.forward([gate_buf], backend, output_name=f"layer_{self.layer_idx}_silu_gate")
            hidden_buf = self.op_mul.forward([silu_gate, up_buf], backend, output_name=f"layer_{self.layer_idx}_mlp_hidden")
            self.device_op_count += 2

            down_w = self._get_weight_buffer("mlp.down_proj.weight")
            if dev_mgr:
                dev_mgr.pin_buffer(down_w.tensor_name)
            try:
                mlp_out = self.op_linear.forward([hidden_buf, down_w], backend, output_name=f"layer_{self.layer_idx}_mlp_out")
                self.device_op_count += 1
            finally:
                if dev_mgr:
                    dev_mgr.unpin_buffer(down_w.tensor_name)

            # -------------------------------------------------------------
            # 8. Residual 2: residual_1 + mlp_out
            # -------------------------------------------------------------
            layer_out = self.op_add.forward([residual_1, mlp_out], backend, output_name=f"layer_{self.layer_idx}_out")
            self.device_op_count += 1

            return layer_out

        finally:
            if dev_mgr is not None and dev_mgr.is_resident(x_buf.tensor_name):
                dev_mgr.unpin_buffer(x_buf.tensor_name)
