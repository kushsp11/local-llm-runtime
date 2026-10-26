"""Hugging Face Hub Model Resolver and Profiler for local-llm-runtime.

Provides automated extraction and canonical resolution of:
- Exact Model Architecture (Flint, Qwen-MoE, Mixtral, DeepSeek, etc.)
- MoE Routing Hyperparameters (num_experts, top_k, scoring_func, norm_topk_prob)
- Official Jinja Chat Templates & System Prompts
- Recommended Generation Config (temperature, top_p, top_k, repetition_penalty)
- Local Profile Caching (.llmrt_profile.json) for instant offline execution
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
import json
import logging
from pathlib import Path
import re
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class HFModelProfile:
    """Canonical model profile resolved from Hugging Face Hub and local manifests."""
    repo_id: str | None = None
    base_model: str | None = None
    architecture: str = "Unknown"
    model_type: str = "Unknown"
    is_moe: bool = False
    moe_schema: str = "dense"  # "flint", "qwen", "mixtral", "deepseek", "dense"
    num_experts: int = 0
    top_k: int = 0
    scoring_func: str = "softmax"  # "softmax", "sigmoid"
    norm_topk_prob: bool = True
    has_shared_expert: bool = False
    shared_expert_intermediate_size: int = 0
    no_rope_layer_indices: list[int] = field(default_factory=list)
    has_attention_sink: bool = False
    temperature: float = 0.7
    top_p: float = 0.95
    top_k_sampling: int = 20
    repetition_penalty: float = 1.15
    chat_template: str | None = None
    resolved_source: str = "local"  # "hub" or "local" or "cache"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HFModelProfile":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


class HFModelResolver:
    """Connects with Hugging Face Hub to disambiguate and enrich model configurations."""

    @staticmethod
    def extract_repo_id(path_or_name: str | Path) -> str | None:
        """Derive canonical Hugging Face repo_id (e.g. 'RecursiveSI/flint-int4') from path or string."""
        s = str(path_or_name).strip()

        # Direct repo ID match: "Org/Model"
        if re.match(r"^[a-zA-Z0-9_\-\.]+\/[a-zA-Z0-9_\-\.]+$", s):
            return s

        p = Path(s).resolve() if Path(s).exists() else Path(s)

        # Check for standard HF cache hub folder: "models--Org--Model"
        for part in reversed(p.parts):
            if part.startswith("models--"):
                clean = part[len("models--"):]
                if "--" in clean:
                    org, model = clean.split("--", 1)
                    return f"{org}/{model}"

        # Check for LM Studio standard layout: ".../models/Org/Model"
        if len(p.parts) >= 2:
            candidate_org = p.parts[-2]
            candidate_name = p.parts[-1]
            if candidate_org not in ("snapshots", "blobs", "models", "refs", ".locks"):
                return f"{candidate_org}/{candidate_name}"

        # Check inside local config.json for _name_or_path
        if p.is_dir() and (p / "config.json").exists():
            try:
                with open(p / "config.json", "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    name_or_path = cfg.get("_name_or_path")
                    if name_or_path and "/" in name_or_path and not name_or_path.startswith("/"):
                        return name_or_path
            except Exception:
                pass

        return None

    @classmethod
    def resolve(
        cls,
        model_path_or_id: str | Path,
        offline_fallback: bool = True,
        force_refresh: bool = False,
    ) -> HFModelProfile:
        """Resolve canonical architecture, MoE routing, and generation parameters."""
        path = Path(model_path_or_id).resolve() if Path(model_path_or_id).exists() else None
        repo_id = cls.extract_repo_id(model_path_or_id)

        # 1. Check local cached profile (.llmrt_profile.json)
        profile_cache_file = None
        if path and path.is_dir():
            profile_cache_file = path / ".llmrt_profile.json"
        elif repo_id:
            cache_dir = Path.home() / ".cache" / "llmrt" / "profiles"
            cache_dir.mkdir(parents=True, exist_ok=True)
            slug = repo_id.replace("/", "--")
            profile_cache_file = cache_dir / f"{slug}.json"

        if not force_refresh and profile_cache_file and profile_cache_file.exists():
            try:
                with open(profile_cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    logger.debug("Loaded cached HF model profile from %s", profile_cache_file)
                    profile = HFModelProfile.from_dict(data)
                    profile.resolved_source = "cache"
                    return profile
            except Exception as e:
                logger.debug("Failed to read profile cache %s: %s", profile_cache_file, e)

        # 2. Local config inspection (baseline)
        local_cfg: dict[str, Any] = {}
        local_gen_cfg: dict[str, Any] = {}
        local_template: str | None = None

        if path and path.is_dir():
            cfg_p = path / "config.json"
            if cfg_p.exists():
                try:
                    with open(cfg_p, "r", encoding="utf-8") as f:
                        local_cfg = json.load(f)
                except Exception:
                    pass

            gen_p = path / "generation_config.json"
            if gen_p.exists():
                try:
                    with open(gen_p, "r", encoding="utf-8") as f:
                        local_gen_cfg = json.load(f)
                except Exception:
                    pass

            jinja_p = path / "chat_template.jinja"
            if jinja_p.exists():
                try:
                    with open(jinja_p, "r", encoding="utf-8") as f:
                        local_template = f.read()
                except Exception:
                    pass

        # 3. Query Hugging Face Hub if online and repo_id available
        hub_info: Any = None
        hub_config: dict[str, Any] = {}
        base_model: str | None = None

        if repo_id:
            try:
                from huggingface_hub import HfApi
                api = HfApi()
                hub_info = api.model_info(repo_id, timeout=4.0)
                if hub_info.config:
                    hub_config = hub_info.config
                if hasattr(hub_info, "card_data") and hub_info.card_data:
                    base_model = getattr(hub_info.card_data, "base_model", None)
            except Exception as e:
                logger.info("Could not fetch remote HF Hub details for '%s': %s (using local data)", repo_id, e)

        # Merge configs: Hub details take precedence for architecture, local for weights
        merged_cfg = {**local_cfg, **hub_config}

        # Determine architecture and model type
        archs = merged_cfg.get("architectures", [])
        arch = archs[0] if (archs and isinstance(archs, list)) else merged_cfg.get("model_type", "Unknown")
        model_type = merged_cfg.get("model_type", arch).lower()

        # Classify MoE architecture
        arch_lower = arch.lower()
        is_flint = "flint" in arch_lower or "flint" in model_type or "flint" in str(repo_id).lower()
        is_qwen_moe = "qwen2moe" in arch_lower or "qwen2_moe" in model_type or ("qwen" in arch_lower and "moe" in arch_lower)
        is_mixtral = "mixtral" in arch_lower or "mixtral" in model_type
        is_deepseek_moe = "deepseek" in arch_lower and ("moe" in arch_lower or "v2" in arch_lower or "v3" in arch_lower or "moe" in model_type)

        # Detect total experts and active experts
        num_experts = int(
            merged_cfg.get("num_experts")
            or merged_cfg.get("num_local_experts")
            or merged_cfg.get("n_routed_experts")
            or 0
        )
        top_k = int(
            merged_cfg.get("num_experts_per_tok")
            or merged_cfg.get("num_experts_per_token")
            or merged_cfg.get("top_k")
            or 0
        )

        # Determine MoE Schema
        if is_flint:
            moe_schema = "flint"
            is_moe = True
            if num_experts == 0:
                num_experts = 256
            if top_k == 0:
                top_k = 6
        elif is_qwen_moe:
            moe_schema = "qwen"
            is_moe = True
            if num_experts == 0:
                num_experts = 60
            if top_k == 0:
                top_k = 4
        elif is_mixtral:
            moe_schema = "mixtral"
            is_moe = True
            if num_experts == 0:
                num_experts = 8
            if top_k == 0:
                top_k = 2
        elif is_deepseek_moe:
            moe_schema = "deepseek"
            is_moe = True
            if num_experts == 0:
                num_experts = 64
            if top_k == 0:
                top_k = 6
        elif num_experts > 1:
            moe_schema = "generic_moe"
            is_moe = True
        else:
            moe_schema = "dense"
            is_moe = False

        # Router scoring function
        scoring_func = str(
            merged_cfg.get("scoring_func")
            or merged_cfg.get("router_score_function")
            or ("sigmoid" if is_flint else "softmax")
        ).lower()

        norm_topk_prob = bool(merged_cfg.get("norm_topk_prob", True))
        shared_size = int(merged_cfg.get("shared_expert_intermediate_size", 0) or 0)
        has_shared_expert = shared_size > 0 or "shared_expert" in str(merged_cfg)

        no_rope_layer_indices = merged_cfg.get("no_rope_layer_indices", [])
        if not isinstance(no_rope_layer_indices, list):
            no_rope_layer_indices = []

        has_attention_sink = bool(
            merged_cfg.get("attention_sink", False)
            or merged_cfg.get("softmax_type") == "learnable"
            or is_flint
        )

        # Sampling hyperparameters
        temperature = float(
            local_gen_cfg.get("temperature")
            or merged_cfg.get("temperature")
            or 0.7
        )
        top_p = float(
            local_gen_cfg.get("top_p")
            or merged_cfg.get("top_p")
            or 0.95
        )
        top_k_sampling = int(
            local_gen_cfg.get("top_k")
            or merged_cfg.get("top_k_sampling")
            or 20
        )
        repetition_penalty = float(
            local_gen_cfg.get("repetition_penalty")
            or (1.15 if is_flint else 1.1)
        )

        # Chat template
        chat_template = local_template
        if not chat_template and hub_config.get("chat_template_jinja"):
            chat_template = hub_config.get("chat_template_jinja")

        resolved_source = "hub" if hub_info else "local"

        profile = HFModelProfile(
            repo_id=repo_id,
            base_model=base_model,
            architecture=arch,
            model_type=model_type,
            is_moe=is_moe,
            moe_schema=moe_schema,
            num_experts=num_experts,
            top_k=top_k,
            scoring_func=scoring_func,
            norm_topk_prob=norm_topk_prob,
            has_shared_expert=has_shared_expert,
            shared_expert_intermediate_size=shared_size,
            no_rope_layer_indices=no_rope_layer_indices,
            has_attention_sink=has_attention_sink,
            temperature=temperature,
            top_p=top_p,
            top_k_sampling=top_k_sampling,
            repetition_penalty=repetition_penalty,
            chat_template=chat_template,
            resolved_source=resolved_source,
        )

        # Cache profile locally if directory is writable
        if profile_cache_file:
            try:
                with open(profile_cache_file, "w", encoding="utf-8") as f:
                    json.dump(profile.to_dict(), f, indent=2)
                logger.info("Saved resolved HF model profile to %s", profile_cache_file)
            except Exception as e:
                logger.debug("Failed to write profile cache to %s: %s", profile_cache_file, e)

        return profile
