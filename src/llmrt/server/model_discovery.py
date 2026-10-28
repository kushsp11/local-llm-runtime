"""Model discovery utility for local-llm-runtime server and UI.

Discovers, inspects, and catalogs pretrained model directories from:
1. ~/.lmstudio/models
2. ./models
3. Custom directories
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


CUSTOM_SEARCH_DIRS: set[str] = set()


def register_custom_model_dir(dir_path: str | Path) -> None:
    """Register an additional custom directory to search for models."""
    p = Path(dir_path).expanduser().resolve()
    if p.exists() and p.is_dir():
        CUSTOM_SEARCH_DIRS.add(str(p))


def discover_local_models(search_dirs: list[str | Path] | None = None) -> list[dict[str, Any]]:
    """Scan candidate directories and return catalog of available models."""
    import os
    if search_dirs is None:
        candidates = [
            Path.home() / ".lmstudio" / "models",
            Path("models"),
            Path.cwd() / "models",
        ]
        # Environment variable support
        env_dirs = os.environ.get("LLMRT_MODELS_PATH", "")
        if env_dirs:
            for d in env_dirs.split(":"):
                if d.strip():
                    candidates.append(Path(d.strip()).expanduser())
        # Custom registered directories
        for c_dir in CUSTOM_SEARCH_DIRS:
            candidates.append(Path(c_dir))
    else:
        candidates = [Path(p) for p in search_dirs]

    discovered: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    for base_dir in candidates:
        if not base_dir.exists() or not base_dir.is_dir():
            continue

        # Look for model directories containing config.json or safetensors/gguf
        for path in base_dir.glob("**"):
            if not path.is_dir():
                continue

            # Skip internal Hugging Face cache and lock directories
            if any(part in ("snapshots", "blobs", ".locks", ".cache") for part in path.parts):
                continue

            # Check if this directory looks like a model root
            has_config = (path / "config.json").exists()
            has_tok = (path / "tokenizer.json").exists()
            safetensors_files = [f for f in path.glob("*.safetensors") if not f.name.endswith(".partial")]
            gguf_files = list(path.glob("*.gguf"))

            # Require actual weight files present on disk (safetensors or gguf)
            if not safetensors_files and not gguf_files:
                continue

            if (has_config and safetensors_files) or gguf_files:
                abs_str = str(path.resolve())
                if abs_str in seen_paths:
                    continue
                seen_paths.add(abs_str)

                # Inspect model with HFModelResolver
                try:
                    from llmrt.models.hf_resolver import HFModelResolver
                    prof = HFModelResolver.resolve(path)
                    arch = prof.architecture
                    is_moe = prof.is_moe
                    num_experts = prof.num_experts if prof.is_moe else None
                    active_experts = prof.top_k if prof.is_moe else None
                    moe_schema = prof.moe_schema
                    repo_id = prof.repo_id or path.name
                except Exception:
                    prof = None
                    arch = "Unknown"
                    is_moe = False
                    num_experts = None
                    active_experts = None
                    moe_schema = "dense"
                    repo_id = path.name

                num_layers = None
                hidden_dim = None
                num_heads = None

                if has_config:
                    try:
                        with open(path / "config.json", "r", encoding="utf-8") as f:
                            cfg = json.load(f)
                            if arch == "Unknown":
                                arch = cfg.get("architectures", ["Unknown"])[0] if cfg.get("architectures") else cfg.get("model_type", "Unknown")
                            num_layers = cfg.get("num_hidden_layers", cfg.get("n_layer"))
                            hidden_dim = cfg.get("hidden_size", cfg.get("n_embd"))
                            num_heads = cfg.get("num_attention_heads", cfg.get("n_head"))
                            if num_experts is None:
                                num_experts = cfg.get("num_experts", cfg.get("num_local_experts", cfg.get("n_routed_experts")))
                            if active_experts is None:
                                active_experts = cfg.get("num_experts_per_tok", cfg.get("num_experts_per_token", cfg.get("num_active_experts")))
                            if not is_moe and num_experts and num_experts > 1:
                                is_moe = True
                    except Exception as e:
                        logger.debug("Failed to read config for %s: %e", path, e)

                # Calculate total disk size
                files = [f for f in path.iterdir() if f.is_file()]
                total_bytes = sum(f.stat().st_size for f in files)
                total_gb = total_bytes / (1024 ** 3)

                # Format detection
                fmt = "safetensors"
                if gguf_files and not safetensors_files:
                    fmt = "gguf"
                elif any("mlx" in str(f).lower() for f in files) or "mlx" in path.name.lower():
                    fmt = "mlx-quantized"

                # Check architecture compatibility
                has_linear_attn = False
                is_mlx_supported_hybrid = False
                if has_config:
                    try:
                        with open(path / "config.json", "r", encoding="utf-8") as f:
                            cfg = json.load(f)
                            text_cfg = cfg.get("text_config", {})
                            ltypes = text_cfg.get("layer_types", cfg.get("layer_types", []))
                            if any("linear" in str(lt).lower() for lt in ltypes):
                                has_linear_attn = True
                            arch_str = str(arch).lower()
                            mtype_str = str(text_cfg.get("model_type", cfg.get("model_type", ""))).lower()
                            if any(k in arch_str or k in mtype_str for k in ("qwen3_5", "qwen3_6", "qwen3_8", "mamba", "recurrent_gemma", "rwkv")):
                                is_mlx_supported_hybrid = True
                    except Exception:
                        pass

                is_supported = True
                unsupported_reason = None
                if fmt == "gguf":
                    is_supported = False
                    unsupported_reason = "GGUF binary format (.gguf) is not supported by the Safetensors MLX engine. Please use Safetensors or MLX-quantized format."
                elif has_linear_attn and not is_mlx_supported_hybrid:
                    is_supported = False
                    unsupported_reason = "Hybrid Linear Attention (linear_attn / SSM) layers are not supported by the Transformer engine."

                discovered.append({
                    "id": path.name,
                    "name": path.name,
                    "repo_id": repo_id,
                    "path": abs_str,
                    "format": fmt,
                    "architecture": arch,
                    "size_gb": round(total_gb, 2),
                    "is_moe": is_moe,
                    "moe_schema": moe_schema,
                    "num_layers": num_layers,
                    "hidden_dim": hidden_dim,
                    "num_heads": num_heads,
                    "num_experts": num_experts,
                    "active_experts": active_experts,
                    "has_tokenizer": has_tok,
                    "has_linear_attn": has_linear_attn,
                    "is_supported": is_supported,
                    "unsupported_reason": unsupported_reason,
                })

    # Sort largest/most capable models first
    discovered.sort(key=lambda m: (m["size_gb"]), reverse=True)
    return discovered
