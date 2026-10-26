"""M23 — Open-Weights MoE Architecture Schema & Mapping.

Provides canonical detection, naming resolution, and tensor role mapping for
open-weights Mixture-of-Experts architectures:
1. Mixtral (Mistral AI Mixtral-8x7B, Mixtral-8x22B)
   - Router: model.layers.{L}.block_sparse_moe.gate.weight
   - Experts: model.layers.{L}.block_sparse_moe.experts.{E}.(w1|gate_proj), w2|down_proj, w3|up_proj
2. Qwen-MoE (Alibaba Qwen1.5-MoE-A2.7B, Qwen2-57B-A14B)
   - Router: model.layers.{L}.mlp.gate.weight
   - Experts: model.layers.{L}.mlp.experts.{E}.(gate_proj, up_proj, down_proj)
   - Shared Expert (optional): model.layers.{L}.mlp.shared_expert.(gate_proj, up_proj, down_proj)
3. DeepSeek-MoE
   - Router: model.layers.{L}.mlp.gate.weight
   - Experts: model.layers.{L}.mlp.experts.{E}.(gate_proj, up_proj, down_proj)
"""
from __future__ import annotations

from enum import Enum
import re
from typing import Any, Sequence

from llmrt.models.manifest import ModelManifest, TensorMetadata


class MoESchema(str, Enum):
    MIXTRAL = "mixtral"
    QWEN = "qwen"
    DEEPSEEK = "deepseek"
    DENSE = "dense"


class MoETensorMapper:
    """Detects and resolves MoE tensor schemas across heterogeneous open-weights architectures."""

    @staticmethod
    def detect_schema(manifest: ModelManifest) -> tuple[MoESchema, dict[str, Any]]:
        """Identify the MoE schema and configuration parameters from a manifest."""
        tensor_names = {t.name for t in manifest.tensors}
        cfg_dict: dict[str, Any] = {}
        if manifest.config is not None:
            if hasattr(manifest.config, "to_dict"):
                cfg_dict = manifest.config.to_dict()
            elif hasattr(manifest.config, "__dict__"):
                cfg_dict = manifest.config.__dict__

        arch = str(cfg_dict.get("architecture", "")).lower()
        model_type = str(cfg_dict.get("model_type", "")).lower()

        # Check 1: Mixtral patterns
        is_mixtral = (
            "mixtral" in arch
            or "mixtral" in model_type
            or any("block_sparse_moe.gate" in name for name in tensor_names)
        )
        if is_mixtral:
            num_experts = int(cfg_dict.get("num_local_experts") or cfg_dict.get("num_experts") or 8)
            top_k = int(cfg_dict.get("num_experts_per_tok") or cfg_dict.get("top_k") or 2)
            return MoESchema.MIXTRAL, {
                "num_experts": num_experts,
                "top_k": top_k,
                "has_shared_expert": False,
            }

        # Check 2: Qwen-MoE / Flint / 3D stacked switch_mlp patterns
        has_moe_tensors = (
            any("mlp.experts." in name for name in tensor_names)
            or any("switch_mlp" in name for name in tensor_names)
            or any("shared_expert" in name for name in tensor_names)
            or any("block_sparse_moe" in name for name in tensor_names)
        )
        is_qwen_moe = (
            ("qwen" in arch or "qwen" in model_type or "flint" in arch or "flint" in model_type)
            and (
                "moe" in arch
                or "moe" in model_type
                or "flint" in model_type
                or has_moe_tensors
            )
        )
        if is_qwen_moe or any("mlp.experts." in name for name in tensor_names) or any("switch_mlp" in name for name in tensor_names):
            num_experts = int(cfg_dict.get("num_experts") or cfg_dict.get("num_local_experts") or 60)
            top_k = int(cfg_dict.get("num_experts_per_tok") or cfg_dict.get("top_k") or 4)
            has_shared = any("shared_expert" in name for name in tensor_names)
            return MoESchema.QWEN, {
                "num_experts": num_experts,
                "top_k": top_k,
                "has_shared_expert": has_shared,
            }

        # Check 3: DeepSeek patterns
        if "deepseek" in arch or "deepseek" in model_type:
            num_experts = int(cfg_dict.get("n_routed_experts") or cfg_dict.get("num_experts") or 64)
            top_k = int(cfg_dict.get("num_experts_per_tok") or cfg_dict.get("top_k") or 6)
            has_shared = any("shared_expert" in name for name in tensor_names)
            return MoESchema.DEEPSEEK, {
                "num_experts": num_experts,
                "top_k": top_k,
                "has_shared_expert": has_shared,
            }

        return MoESchema.DENSE, {"num_experts": 0, "top_k": 0, "has_shared_expert": False}

    @staticmethod
    def get_router_gate_name(schema: MoESchema, layer_idx: int) -> str:
        """Return the manifest tensor name for layer L's gating router."""
        if schema == MoESchema.MIXTRAL:
            return f"model.layers.{layer_idx}.block_sparse_moe.gate.weight"
        elif schema in (MoESchema.QWEN, MoESchema.DEEPSEEK):
            return f"model.layers.{layer_idx}.mlp.gate.weight"
        raise ValueError(f"Schema {schema} does not have an MoE router")

    @staticmethod
    def resolve_expert_names(
        schema: MoESchema,
        layer_idx: int,
        expert_idx: int,
        manifest: ModelManifest,
    ) -> tuple[str, str, str]:
        """Resolve actual (gate_proj, up_proj, down_proj) tensor names for expert E in layer L."""
        index = manifest._tensor_index if hasattr(manifest, "_tensor_index") else {t.name: t for t in manifest.tensors}

        if schema == MoESchema.MIXTRAL:
            pfx = f"model.layers.{layer_idx}.block_sparse_moe.experts.{expert_idx}"
            # Mixtral HF format: w1=gate_proj, w3=up_proj, w2=down_proj
            if f"{pfx}.w1.weight" in index:
                return (f"{pfx}.w1.weight", f"{pfx}.w3.weight", f"{pfx}.w2.weight")
            # Alternative format: gate_proj, up_proj, down_proj
            return (f"{pfx}.gate_proj.weight", f"{pfx}.up_proj.weight", f"{pfx}.down_proj.weight")

        elif schema in (MoESchema.QWEN, MoESchema.DEEPSEEK):
            pfx = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}"
            return (f"{pfx}.gate_proj.weight", f"{pfx}.up_proj.weight", f"{pfx}.down_proj.weight")

        raise ValueError(f"Schema {schema} does not have expert slices")

    @staticmethod
    def resolve_shared_expert_names(
        schema: MoESchema,
        layer_idx: int,
        manifest: ModelManifest,
    ) -> tuple[str, str, str] | None:
        """Resolve optional shared expert tensor names (e.g. Qwen2-MoE, Flint)."""
        index = manifest._tensor_index if hasattr(manifest, "_tensor_index") else {t.name: t for t in manifest.tensors}
        for base in (f"model.layers.{layer_idx}.mlp.shared_expert", f"language_model.model.layers.{layer_idx}.mlp.shared_expert"):
            if f"{base}.gate_proj.weight" in index:
                return (f"{base}.gate_proj.weight", f"{base}.up_proj.weight", f"{base}.down_proj.weight")
        return None
