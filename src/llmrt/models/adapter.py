from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

from llmrt.execution.graph import ExecutionGraph
from llmrt.models.manifest import ModelManifest, TensorMetadata


class UnsupportedArchitectureError(ValueError):
    """Raised when encountering an unsupported model architecture."""
    pass


@runtime_checkable
class ModelArchitectureAdapter(Protocol):
    """Interface for architecture-specific execution graph builders."""

    def can_adapt(self, manifest: ModelManifest) -> bool:
        """Check if this adapter supports the given manifest."""
        ...

    def build_execution_graph(self, manifest: ModelManifest) -> ExecutionGraph:
        """Construct an ExecutionGraph representing layer and tensor computation dependencies."""
        ...


class LlamaArchitectureAdapter:
    """Adapter for LLaMA-style decoder-only transformer architectures.

    Recognizes standard tensor naming:
    - Embedding: `model.embed_tokens.weight`
    - Per-layer Attention:
        - `model.layers.{i}.input_layernorm.weight`
        - `model.layers.{i}.self_attn.q_proj.weight`
        - `model.layers.{i}.self_attn.k_proj.weight`
        - `model.layers.{i}.self_attn.v_proj.weight`
        - `model.layers.{i}.self_attn.o_proj.weight`
    - Per-layer MLP:
        - `model.layers.{i}.post_attention_layernorm.weight`
        - `model.layers.{i}.mlp.gate_proj.weight`
        - `model.layers.{i}.mlp.up_proj.weight`
        - `model.layers.{i}.mlp.down_proj.weight`
    - Final Norm & Head:
        - `model.norm.weight`
        - `lm_head.weight`
    """

    SUPPORTED_NAMES = {
        "llama",
        "llamaforcausallm",
        "mistral",
        "mistralforcausallm",
        "qwen2",
        "qwen2forcausallm",
    }

    # Regex for extracting layer index and subcomponent
    LAYER_REGEX = re.compile(r"model\.layers\.(\d+)\.(.+)")

    def can_adapt(self, manifest: ModelManifest) -> bool:
        arch_norm = manifest.architecture.lower().replace("_", "").replace("-", "")
        if any(s in arch_norm for s in self.SUPPORTED_NAMES):
            return True

        # Check tensor naming signature (presence of model.layers.*.self_attn)
        for t in manifest.tensors:
            if "self_attn" in t.name or "embed_tokens" in t.name:
                return True
        return False

    def build_execution_graph(self, manifest: ModelManifest) -> ExecutionGraph:
        if not self.can_adapt(manifest):
            raise UnsupportedArchitectureError(
                f"Architecture '{manifest.architecture}' is not supported by LlamaArchitectureAdapter"
            )

        graph = ExecutionGraph(name=f"graph_{manifest.model_name}")

        # Group tensors by layer
        layer_tensors: dict[int, dict[str, str]] = {}
        global_tensors: dict[str, str] = {}

        for t in manifest.tensors:
            m = self.LAYER_REGEX.match(t.name)
            if m:
                layer_idx = int(m.group(1))
                sub_name = m.group(2)
                if layer_idx not in layer_tensors:
                    layer_tensors[layer_idx] = {}
                layer_tensors[layer_idx][sub_name] = t.name
            else:
                global_tensors[t.name] = t.name

        sorted_layers = sorted(layer_tensors.keys())
        prev_node: str | None = None

        # 1. Embedding node
        embed_tensor = None
        for name in ("model.embed_tokens.weight", "embed_tokens.weight", "transformer.wte.weight"):
            if name in global_tensors:
                embed_tensor = name
                break

        if embed_tensor:
            node_name = "embedding"
            graph.add_node(
                node_name,
                inputs=[embed_tensor],
                outputs=["hidden_0"],
                metadata={"role": "embedding", "layer": None},
            )
            prev_node = node_name

        # 2. Transformer layers
        for layer_idx in sorted_layers:
            t_map = layer_tensors[layer_idx]

            # (a) Input LayerNorm
            in_ln = t_map.get("input_layernorm.weight")
            node_in_ln = f"layer_{layer_idx}_input_layernorm"
            deps = [prev_node] if prev_node else []
            graph.add_node(
                node_in_ln,
                inputs=[in_ln] if in_ln else [],
                outputs=[f"normed_attn_in_{layer_idx}"],
                dependencies=deps,
                metadata={"role": "layer_norm", "layer": layer_idx},
            )

            # (b) Q, K, V Projections
            q_w = t_map.get("self_attn.q_proj.weight")
            k_w = t_map.get("self_attn.k_proj.weight")
            v_w = t_map.get("self_attn.v_proj.weight")

            node_qkv = f"layer_{layer_idx}_qkv_proj"
            qkv_inputs = [w for w in (q_w, k_w, v_w) if w]
            graph.add_node(
                node_qkv,
                inputs=qkv_inputs,
                outputs=[f"q_{layer_idx}", f"k_{layer_idx}", f"v_{layer_idx}"],
                dependencies=[node_in_ln],
                metadata={"role": "qkv_projection", "layer": layer_idx},
            )

            # (c) Attention Core (scores & context)
            node_attn_core = f"layer_{layer_idx}_attention_core"
            graph.add_node(
                node_attn_core,
                inputs=[],
                outputs=[f"attn_context_{layer_idx}"],
                dependencies=[node_qkv],
                metadata={"role": "attention_core", "layer": layer_idx},
            )

            # (d) Attention Output Projection
            o_w = t_map.get("self_attn.o_proj.weight")
            node_attn_out = f"layer_{layer_idx}_attn_output"
            graph.add_node(
                node_attn_out,
                inputs=[o_w] if o_w else [],
                outputs=[f"attn_out_{layer_idx}"],
                dependencies=[node_attn_core],
                metadata={"role": "attention_output", "layer": layer_idx},
            )

            # (e) Post Attention LayerNorm
            post_ln = t_map.get("post_attention_layernorm.weight")
            node_post_ln = f"layer_{layer_idx}_post_attention_layernorm"
            graph.add_node(
                node_post_ln,
                inputs=[post_ln] if post_ln else [],
                outputs=[f"normed_mlp_in_{layer_idx}"],
                dependencies=[node_attn_out],
                metadata={"role": "layer_norm", "layer": layer_idx},
            )

            # (f) MLP Gate & Up Projection
            gate_w = t_map.get("mlp.gate_proj.weight")
            up_w = t_map.get("mlp.up_proj.weight")
            node_mlp_gate_up = f"layer_{layer_idx}_mlp_gate_up"
            mlp_in = [w for w in (gate_w, up_w) if w]
            graph.add_node(
                node_mlp_gate_up,
                inputs=mlp_in,
                outputs=[f"mlp_intermediate_{layer_idx}"],
                dependencies=[node_post_ln],
                metadata={"role": "mlp_gate_up", "layer": layer_idx},
            )

            # (g) MLP Down Projection
            down_w = t_map.get("mlp.down_proj.weight")
            node_mlp_down = f"layer_{layer_idx}_mlp_down"
            graph.add_node(
                node_mlp_down,
                inputs=[down_w] if down_w else [],
                outputs=[f"layer_out_{layer_idx}"],
                dependencies=[node_mlp_gate_up],
                metadata={"role": "mlp_down", "layer": layer_idx},
            )

            prev_node = node_mlp_down

        # 3. Final LayerNorm
        final_norm_w = None
        for name in ("model.norm.weight", "norm.weight", "transformer.ln_f.weight"):
            if name in global_tensors:
                final_norm_w = name
                break

        if final_norm_w:
            node_fn = "final_layernorm"
            deps = [prev_node] if prev_node else []
            graph.add_node(
                node_fn,
                inputs=[final_norm_w],
                outputs=["final_normed_hidden"],
                dependencies=deps,
                metadata={"role": "final_norm", "layer": None},
            )
            prev_node = node_fn

        # 4. LM Head projection
        lm_head_w = None
        for name in ("lm_head.weight", "model.lm_head.weight"):
            if name in global_tensors:
                lm_head_w = name
                break

        if not lm_head_w and embed_tensor:
            # Check if tied word embeddings is indicated by config or by absence of separate lm_head
            tie = False
            if manifest.config is not None:
                tie = getattr(manifest.config, "tie_word_embeddings", False)
                if not tie and isinstance(manifest.config, dict):
                    tie = manifest.config.get("tie_word_embeddings", False)
            if tie or embed_tensor:
                lm_head_w = embed_tensor

        if lm_head_w:
            node_head = "lm_head"
            deps = [prev_node] if prev_node else []
            graph.add_node(
                node_head,
                inputs=[lm_head_w],
                outputs=["logits"],
                dependencies=deps,
                metadata={"role": "lm_head", "layer": None},
            )

        # Validate complete graph and ensure all required tensors exist in manifest
        graph.validate()
        manifest_tensor_names = {t.name for t in manifest.tensors}
        for g_tensor in graph.required_tensors:
            if g_tensor not in manifest_tensor_names:
                raise ValueError(
                    f"Graph node references tensor '{g_tensor}' which does not exist in ModelManifest!"
                )

        return graph
