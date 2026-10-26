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
    FLINT = "flint"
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

        # Connect with HFModelResolver if source path or model name is present
        source_dir = None
        if manifest.source_files and len(manifest.source_files) > 0:
            source_dir = manifest.source_files[0].parent
        elif manifest.metadata.get("model_dir"):
            source_dir = manifest.metadata["model_dir"]

        identifier = source_dir or manifest.model_name
        if identifier:
            try:
                from llmrt.models.hf_resolver import HFModelResolver
                prof = HFModelResolver.resolve(identifier)
                if prof.is_moe:
                    schema_map = {
                        "flint": MoESchema.FLINT,
                        "qwen": MoESchema.QWEN,
                        "mixtral": MoESchema.MIXTRAL,
                        "deepseek": MoESchema.DEEPSEEK,
                    }
                    resolved_schema = schema_map.get(prof.moe_schema, MoESchema.FLINT if "flint" in prof.architecture.lower() else MoESchema.QWEN)
                    has_shared = any("shared_expert" in name for name in tensor_names) or prof.has_shared_expert
                    num_experts = int(cfg_dict.get("num_experts") or cfg_dict.get("num_local_experts") or prof.num_experts)
                    top_k = int(cfg_dict.get("num_experts_per_tok") or cfg_dict.get("top_k") or prof.top_k)
                    return resolved_schema, {
                        "num_experts": num_experts,
                        "top_k": top_k,
                        "has_shared_expert": has_shared,
                        "scoring_func": prof.scoring_func,
                        "norm_topk_prob": prof.norm_topk_prob,
                    }
            except Exception:
                pass

        # Fallback Check 1: Flint patterns (sigmoid router, 3D stacked switch_mlp, or flint name)
        is_flint = (
            "flint" in arch
            or "flint" in model_type
            or any("switch_mlp" in name for name in tensor_names)
        )
        if is_flint:
            num_experts = int(cfg_dict.get("num_experts") or cfg_dict.get("num_local_experts") or 256)
            top_k = int(cfg_dict.get("num_experts_per_tok") or cfg_dict.get("top_k") or 6)
            has_shared = any("shared_expert" in name for name in tensor_names)
            return MoESchema.FLINT, {
                "num_experts": num_experts,
                "top_k": top_k,
                "has_shared_expert": has_shared,
                "scoring_func": "sigmoid",
                "norm_topk_prob": True,
            }

        # Check 2: Mixtral patterns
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
                "scoring_func": "softmax",
                "norm_topk_prob": True,
            }

        # Check 3: Qwen-MoE patterns
        is_qwen_moe = (
            ("qwen" in arch or "qwen" in model_type)
            and ("moe" in arch or "moe" in model_type or any("mlp.experts." in name for name in tensor_names))
        )
        if is_qwen_moe or any("mlp.experts." in name for name in tensor_names):
            num_experts = int(cfg_dict.get("num_experts") or cfg_dict.get("num_local_experts") or 60)
            top_k = int(cfg_dict.get("num_experts_per_tok") or cfg_dict.get("top_k") or 4)
            has_shared = any("shared_expert" in name for name in tensor_names)
            return MoESchema.QWEN, {
                "num_experts": num_experts,
                "top_k": top_k,
                "has_shared_expert": has_shared,
                "scoring_func": "softmax",
                "norm_topk_prob": True,
            }

        # Check 4: DeepSeek patterns
        if "deepseek" in arch or "deepseek" in model_type:
            num_experts = int(cfg_dict.get("n_routed_experts") or cfg_dict.get("num_experts") or 64)
            top_k = int(cfg_dict.get("num_experts_per_tok") or cfg_dict.get("top_k") or 6)
            has_shared = any("shared_expert" in name for name in tensor_names)
            return MoESchema.DEEPSEEK, {
                "num_experts": num_experts,
                "top_k": top_k,
                "has_shared_expert": has_shared,
                "scoring_func": "softmax",
                "norm_topk_prob": True,
            }

        return MoESchema.DENSE, {"num_experts": 0, "top_k": 0, "has_shared_expert": False, "scoring_func": "softmax", "norm_topk_prob": True}

    @staticmethod
    def get_router_gate_name(schema: MoESchema, layer_idx: int) -> str:
        """Return the manifest tensor name for layer L's gating router."""
        if schema == MoESchema.MIXTRAL:
            return f"model.layers.{layer_idx}.block_sparse_moe.gate.weight"
        elif schema in (MoESchema.FLINT, MoESchema.QWEN, MoESchema.DEEPSEEK):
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

        elif schema in (MoESchema.FLINT, MoESchema.QWEN, MoESchema.DEEPSEEK):
            pfx = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}"
            if f"{pfx}.gate_proj.weight" in index:
                return (f"{pfx}.gate_proj.weight", f"{pfx}.up_proj.weight", f"{pfx}.down_proj.weight")
            # 3D stacked switch_mlp format
            s_pfx = f"model.layers.{layer_idx}.mlp.switch_mlp"
            if f"{s_pfx}.gate_proj.weight" in index:
                return (f"{s_pfx}.gate_proj.weight", f"{s_pfx}.up_proj.weight", f"{s_pfx}.down_proj.weight")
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
