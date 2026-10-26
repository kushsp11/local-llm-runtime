"""M20 — Sparse Mixture-of-Experts Synthetic Fixture Generator.

Creates realistic Mixtral / Sparse MoE safetensors fixtures with:
- Router gating matrix: model.layers.{L}.block_sparse_moe.gate.weight [num_experts, hidden_dim]
- Independent experts: model.layers.{L}.block_sparse_moe.experts.{e}.{gate,up,down}_proj.weight
- Standard self-attention and layernorm weights
- Complete JSON config for architecture parsing
"""
from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any

from llmrt.models.moe import MoEConfig


def create_moe_fixture(
    dest_dir: Path,
    num_layers: int = 2,
    hidden_dim: int = 64,
    intermediate_dim: int = 128,
    num_experts: int = 8,
    top_k: int = 2,
    vocab_size: int = 32,
    dtype: str = "F16",
    base_seed: int = 42,
    schema: str = "mixtral",
    use_w1_w2_w3: bool = False,
    has_shared_expert: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Create a complete Sparse MoE model directory with config.json and model.safetensors.

    Supports both Mixtral-style and Qwen-style MoE architectures.
    """
    import numpy as np

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(base_seed)

    if schema == "mixtral":
        arch_name = "MixtralForCausalLM"
        model_type = "mixtral"
    elif schema == "qwen":
        arch_name = "Qwen2MoEForCausalLM"
        model_type = "qwen2_moe"
    else:
        arch_name = "SparseMoEForCausalLM"
        model_type = "sparse_moe"

    config_dict = {
        "architectures": [arch_name],
        "model_type": model_type,
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_dim,
        "intermediate_size": intermediate_dim,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_local_experts": num_experts,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
    }

    config_path = dest_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2)

    tensors: dict[str, np.ndarray] = {}

    # Static tables
    tensors["model.embed_tokens.weight"] = rng.normal(0, 0.02, (vocab_size, hidden_dim)).astype(np.float16)
    tensors["model.norm.weight"] = np.ones((hidden_dim,), dtype=np.float16)
    tensors["lm_head.weight"] = rng.normal(0, 0.02, (vocab_size, hidden_dim)).astype(np.float16)

    # Per-layer weights
    for L in range(num_layers):
        pfx = f"model.layers.{L}"
        tensors[f"{pfx}.input_layernorm.weight"] = np.ones((hidden_dim,), dtype=np.float16)
        tensors[f"{pfx}.self_attn.q_proj.weight"] = rng.normal(0, 0.02, (hidden_dim, hidden_dim)).astype(np.float16)
        tensors[f"{pfx}.self_attn.k_proj.weight"] = rng.normal(0, 0.02, (hidden_dim, hidden_dim)).astype(np.float16)
        tensors[f"{pfx}.self_attn.v_proj.weight"] = rng.normal(0, 0.02, (hidden_dim, hidden_dim)).astype(np.float16)
        tensors[f"{pfx}.self_attn.o_proj.weight"] = rng.normal(0, 0.02, (hidden_dim, hidden_dim)).astype(np.float16)
        tensors[f"{pfx}.post_attention_layernorm.weight"] = np.ones((hidden_dim,), dtype=np.float16)

        if schema == "mixtral":
            # Mixtral router gate
            tensors[f"{pfx}.block_sparse_moe.gate.weight"] = rng.normal(0, 0.02, (num_experts, hidden_dim)).astype(np.float16)

            for e in range(num_experts):
                e_pfx = f"{pfx}.block_sparse_moe.experts.{e}"
                if use_w1_w2_w3:
                    tensors[f"{e_pfx}.w1.weight"] = rng.normal(0, 0.02, (intermediate_dim, hidden_dim)).astype(np.float16)
                    tensors[f"{e_pfx}.w3.weight"] = rng.normal(0, 0.02, (intermediate_dim, hidden_dim)).astype(np.float16)
                    tensors[f"{e_pfx}.w2.weight"] = rng.normal(0, 0.02, (hidden_dim, intermediate_dim)).astype(np.float16)
                else:
                    tensors[f"{e_pfx}.gate_proj.weight"] = rng.normal(0, 0.02, (intermediate_dim, hidden_dim)).astype(np.float16)
                    tensors[f"{e_pfx}.up_proj.weight"] = rng.normal(0, 0.02, (intermediate_dim, hidden_dim)).astype(np.float16)
                    tensors[f"{e_pfx}.down_proj.weight"] = rng.normal(0, 0.02, (hidden_dim, intermediate_dim)).astype(np.float16)

        elif schema == "qwen":
            # Qwen router gate
            tensors[f"{pfx}.mlp.gate.weight"] = rng.normal(0, 0.02, (num_experts, hidden_dim)).astype(np.float16)

            for e in range(num_experts):
                e_pfx = f"{pfx}.mlp.experts.{e}"
                tensors[f"{e_pfx}.gate_proj.weight"] = rng.normal(0, 0.02, (intermediate_dim, hidden_dim)).astype(np.float16)
                tensors[f"{e_pfx}.up_proj.weight"] = rng.normal(0, 0.02, (intermediate_dim, hidden_dim)).astype(np.float16)
                tensors[f"{e_pfx}.down_proj.weight"] = rng.normal(0, 0.02, (hidden_dim, intermediate_dim)).astype(np.float16)

            if has_shared_expert:
                s_pfx = f"{pfx}.mlp.shared_expert"
                tensors[f"{s_pfx}.gate_proj.weight"] = rng.normal(0, 0.02, (intermediate_dim, hidden_dim)).astype(np.float16)
                tensors[f"{s_pfx}.up_proj.weight"] = rng.normal(0, 0.02, (intermediate_dim, hidden_dim)).astype(np.float16)
                tensors[f"{s_pfx}.down_proj.weight"] = rng.normal(0, 0.02, (hidden_dim, intermediate_dim)).astype(np.float16)

    # Serialize to safetensors
    weights_path = dest_dir / "model.safetensors"
    _write_numpy_safetensors(weights_path, tensors)

    return dest_dir, {k: v.tolist() for k, v in tensors.items()}


def _write_numpy_safetensors(path: Path, tensor_dict: dict[str, Any]) -> None:
    """Serialize numpy tensor dict into valid single-file safetensors binary."""
    header: dict[str, Any] = {}
    offset = 0

    byte_buffers: list[bytes] = []
    for name, arr in tensor_dict.items():
        raw = arr.tobytes()
        nbytes = len(raw)
        dtype_str = "F16" if arr.dtype == "float16" else "F32"
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
        byte_buffers.append(raw)

    header_json = json.dumps(header).encode("utf-8")
    # Pad to 8-byte alignment
    pad_len = (8 - (len(header_json) % 8)) % 8
    header_json += b" " * pad_len
    header_len = len(header_json)

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", header_len))
        f.write(header_json)
        for b in byte_buffers:
            f.write(b)
