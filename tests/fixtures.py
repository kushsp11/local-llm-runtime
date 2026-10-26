from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llmrt.models.safetensors_parser import DTYPE_ITEMSIZE


def create_synthetic_safetensors_file(
    path: Path,
    tensors: dict[str, dict[str, Any]],
    metadata: dict[str, str] | None = None,
) -> int:
    """Create a valid safetensors binary file with custom tensors and payloads.

    tensors: dict of {tensor_name: {"dtype": "F32", "shape": [dim0, dim1], "pattern": b"..." or None}}
    Returns the total file size in bytes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    header_dict: dict[str, Any] = {}
    if metadata:
        header_dict["__metadata__"] = metadata

    current_data_offset = 0
    tensor_payloads: list[bytes] = []

    for name, spec in tensors.items():
        dtype = spec["dtype"]
        shape = list(spec["shape"])
        itemsize = DTYPE_ITEMSIZE[dtype]

        num_elements = 1
        for dim in shape:
            num_elements *= dim
        nbytes = num_elements * itemsize

        data_bytes = spec.get("data")
        pattern = spec.get("pattern")
        if data_bytes is not None:
            if len(data_bytes) != nbytes:
                raise ValueError(f"Tensor '{name}' specified {len(data_bytes)} data bytes but shape requires {nbytes} bytes")
            payload = data_bytes
        elif pattern:
            payload = (pattern * (nbytes // len(pattern) + 1))[:nbytes]
        else:
            base = f"PAYLOAD_{name}".encode("utf-8")
            if len(base) >= nbytes:
                payload = base[:nbytes]
            else:
                payload = base.ljust(nbytes, b"\x00")

        end_offset = current_data_offset + nbytes
        header_dict[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [current_data_offset, end_offset],
        }
        tensor_payloads.append(payload)
        current_data_offset = end_offset

    header_json = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    header_len = len(header_json)

    with open(path, "wb") as f:
        f.write(header_len.to_bytes(8, byteorder="little", signed=False))
        f.write(header_json)
        for payload in tensor_payloads:
            f.write(payload)

    return path.stat().st_size



def create_llama_style_fixture(
    path: Path,
    num_layers: int = 2,
    hidden_dim: int = 16,
    intermediate_dim: int = 32,
    dtype: str = "F16",
) -> Path:
    """Generate a realistic LLaMA-style safetensors model fixture."""
    tensors: dict[str, dict[str, Any]] = {}

    # Embedding: [vocab_size=64, hidden_dim]
    tensors["model.embed_tokens.weight"] = {
        "dtype": dtype,
        "shape": [64, hidden_dim],
        "pattern": b"EMBED",
    }

    # Layers
    for l in range(num_layers):
        pfx = f"model.layers.{l}"
        # Attention
        tensors[f"{pfx}.input_layernorm.weight"] = {"dtype": dtype, "shape": [hidden_dim]}
        tensors[f"{pfx}.self_attn.q_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": f"Q_{l}".encode()}
        tensors[f"{pfx}.self_attn.k_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": f"K_{l}".encode()}
        tensors[f"{pfx}.self_attn.v_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": f"V_{l}".encode()}
        tensors[f"{pfx}.self_attn.o_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": f"O_{l}".encode()}
        # MLP
        tensors[f"{pfx}.post_attention_layernorm.weight"] = {"dtype": dtype, "shape": [hidden_dim]}
        tensors[f"{pfx}.mlp.gate_proj.weight"] = {"dtype": dtype, "shape": [intermediate_dim, hidden_dim], "pattern": f"GATE_{l}".encode()}
        tensors[f"{pfx}.mlp.up_proj.weight"] = {"dtype": dtype, "shape": [intermediate_dim, hidden_dim], "pattern": f"UP_{l}".encode()}
        tensors[f"{pfx}.mlp.down_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, intermediate_dim], "pattern": f"DOWN_{l}".encode()}

    # Final norm & head
    tensors["model.norm.weight"] = {"dtype": dtype, "shape": [hidden_dim]}
    tensors["lm_head.weight"] = {"dtype": dtype, "shape": [64, hidden_dim], "pattern": b"HEAD"}

    create_synthetic_safetensors_file(
        path,
        tensors=tensors,
        metadata={"format": "pt", "architecture": "LlamaForCausalLM"},
    )

    # Also create sibling config.json
    config_dict = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_dim,
        "intermediate_size": intermediate_dim,
        "vocab_size": 64,
        "num_attention_heads": 2,
    }
    (path.parent / "config.json").write_text(json.dumps(config_dict, indent=2))

    return path


def create_mistral_style_fixture(
    path: Path,
    num_layers: int = 2,
    hidden_dim: int = 16,
    intermediate_dim: int = 32,
    dtype: str = "F16",
) -> Path:
    """Generate a realistic Mistral-7B style safetensors model fixture."""
    path = create_llama_style_fixture(
        path, num_layers=num_layers, hidden_dim=hidden_dim, intermediate_dim=intermediate_dim, dtype=dtype
    )
    # Update config.json to reflect MistralForCausalLM
    config_dict = {
        "architectures": ["MistralForCausalLM"],
        "model_type": "mistral",
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_dim,
        "intermediate_size": intermediate_dim,
        "vocab_size": 64,
        "num_attention_heads": 2,
        "sliding_window": 4096,
    }
    (path.parent / "config.json").write_text(json.dumps(config_dict, indent=2))
    return path


def create_qwen2_style_fixture(
    path: Path,
    num_layers: int = 2,
    hidden_dim: int = 16,
    intermediate_dim: int = 32,
    dtype: str = "F16",
) -> Path:
    """Generate a realistic Qwen2 style safetensors model fixture."""
    path = create_llama_style_fixture(
        path, num_layers=num_layers, hidden_dim=hidden_dim, intermediate_dim=intermediate_dim, dtype=dtype
    )
    # Update config.json to reflect Qwen2ForCausalLM
    config_dict = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_dim,
        "intermediate_size": intermediate_dim,
        "vocab_size": 64,
        "num_attention_heads": 2,
    }
    (path.parent / "config.json").write_text(json.dumps(config_dict, indent=2))
    return path


def create_multishard_llama_fixture(
    directory: Path,
    num_layers: int = 2,
    hidden_dim: int = 16,
    intermediate_dim: int = 32,
    dtype: str = "F16",
) -> Path:
    """Generate a multi-shard LLaMA model fixture (2 shards + model.safetensors.index.json)."""
    directory.mkdir(parents=True, exist_ok=True)
    shard1_path = directory / "model-00001-of-00002.safetensors"
    shard2_path = directory / "model-00002-of-00002.safetensors"

    tensors_s1: dict[str, dict[str, Any]] = {}
    tensors_s2: dict[str, dict[str, Any]] = {}

    # Shard 1: Embedding and Layer 0
    tensors_s1["model.embed_tokens.weight"] = {
        "dtype": dtype,
        "shape": [64, hidden_dim],
        "pattern": b"EMBED_S1",
    }
    pfx0 = "model.layers.0"
    tensors_s1[f"{pfx0}.input_layernorm.weight"] = {"dtype": dtype, "shape": [hidden_dim]}
    tensors_s1[f"{pfx0}.self_attn.q_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": b"Q_0_S1"}
    tensors_s1[f"{pfx0}.self_attn.k_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": b"K_0_S1"}
    tensors_s1[f"{pfx0}.self_attn.v_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": b"V_0_S1"}
    tensors_s1[f"{pfx0}.self_attn.o_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": b"O_0_S1"}
    tensors_s1[f"{pfx0}.post_attention_layernorm.weight"] = {"dtype": dtype, "shape": [hidden_dim]}
    tensors_s1[f"{pfx0}.mlp.gate_proj.weight"] = {"dtype": dtype, "shape": [intermediate_dim, hidden_dim], "pattern": b"GATE_0_S1"}
    tensors_s1[f"{pfx0}.mlp.up_proj.weight"] = {"dtype": dtype, "shape": [intermediate_dim, hidden_dim], "pattern": b"UP_0_S1"}
    tensors_s1[f"{pfx0}.mlp.down_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, intermediate_dim], "pattern": b"DOWN_0_S1"}

    # Shard 2: Layer 1, Norm, LM head
    pfx1 = "model.layers.1"
    tensors_s2[f"{pfx1}.input_layernorm.weight"] = {"dtype": dtype, "shape": [hidden_dim]}
    tensors_s2[f"{pfx1}.self_attn.q_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": b"Q_1_S2"}
    tensors_s2[f"{pfx1}.self_attn.k_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": b"K_1_S2"}
    tensors_s2[f"{pfx1}.self_attn.v_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": b"V_1_S2"}
    tensors_s2[f"{pfx1}.self_attn.o_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, hidden_dim], "pattern": b"O_1_S2"}
    tensors_s2[f"{pfx1}.post_attention_layernorm.weight"] = {"dtype": dtype, "shape": [hidden_dim]}
    tensors_s2[f"{pfx1}.mlp.gate_proj.weight"] = {"dtype": dtype, "shape": [intermediate_dim, hidden_dim], "pattern": b"GATE_1_S2"}
    tensors_s2[f"{pfx1}.mlp.up_proj.weight"] = {"dtype": dtype, "shape": [intermediate_dim, hidden_dim], "pattern": b"UP_1_S2"}
    tensors_s2[f"{pfx1}.mlp.down_proj.weight"] = {"dtype": dtype, "shape": [hidden_dim, intermediate_dim], "pattern": b"DOWN_1_S2"}
    tensors_s2["model.norm.weight"] = {"dtype": dtype, "shape": [hidden_dim]}
    tensors_s2["lm_head.weight"] = {"dtype": dtype, "shape": [64, hidden_dim], "pattern": b"HEAD_S2"}

    create_synthetic_safetensors_file(shard1_path, tensors=tensors_s1)
    create_synthetic_safetensors_file(shard2_path, tensors=tensors_s2)

    # Create weight_map in index
    weight_map = {t: shard1_path.name for t in tensors_s1}
    weight_map.update({t: shard2_path.name for t in tensors_s2})
    index_dict = {
        "metadata": {"total_size": 0},
        "weight_map": weight_map,
    }
    (directory / "model.safetensors.index.json").write_text(json.dumps(index_dict, indent=2))

    config_dict = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": hidden_dim,
        "intermediate_size": intermediate_dim,
        "vocab_size": 64,
        "num_attention_heads": 2,
    }
    (directory / "config.json").write_text(json.dumps(config_dict, indent=2))

    return directory


def generate_deterministic_floats(count: int, seed: int = 42) -> list[float]:
    """Generate reproducible deterministic float sequence in [-0.5, 0.5] range."""
    vals: list[float] = []
    curr = seed
    for _ in range(count):
        curr = (curr * 1103515245 + 12345) & 0x7FFFFFFF
        v = (curr / 0x7FFFFFFF) - 0.5
        vals.append(round(v, 6))
    return vals


def create_m4a_decoder_fixture(
    path: Path,
    hidden_dim: int = 64,
    intermediate_dim: int = 128,
    num_heads: int = 4,
    dtype: str = "F32",
    seed: int = 42,
) -> tuple[Path, dict[str, Any]]:
    """Generate a valid LLaMA single-layer Safetensors fixture with real deterministic float weights.

    Returns (file_path, python_weights_dict) for CPU reference validation.
    """
    import struct

    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, dict[str, Any]] = {}
    cpu_weights: dict[str, Any] = {}

    curr_seed = seed

    def pack_floats(shape: list[int]) -> tuple[bytes, Any]:
        nonlocal curr_seed
        num_el = 1
        for s in shape:
            num_el *= s
        fl_list = generate_deterministic_floats(num_el, seed=curr_seed)
        curr_seed += 1
        b = struct.pack(f"{num_el}f", *fl_list)
        if len(shape) == 1:
            nested = fl_list
        elif len(shape) == 2:
            nested = [fl_list[i * shape[1] : (i + 1) * shape[1]] for i in range(shape[0])]
        else:
            nested = fl_list
        return b, nested

    pfx = "model.layers.0"

    # 1. input_layernorm.weight: [hidden_dim]
    b_in_ln, cpu_weights["input_layernorm"] = pack_floats([hidden_dim])
    tensors[f"{pfx}.input_layernorm.weight"] = {"dtype": dtype, "shape": [hidden_dim], "data": b_in_ln}

    # 2. Attention projections: [hidden_dim, hidden_dim]
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        b_p, cpu_weights[proj] = pack_floats([hidden_dim, hidden_dim])
        tensors[f"{pfx}.self_attn.{proj}.weight"] = {
            "dtype": dtype,
            "shape": [hidden_dim, hidden_dim],
            "data": b_p,
        }

    # 3. post_attention_layernorm.weight: [hidden_dim]
    b_post_ln, cpu_weights["post_attention_layernorm"] = pack_floats([hidden_dim])
    tensors[f"{pfx}.post_attention_layernorm.weight"] = {
        "dtype": dtype,
        "shape": [hidden_dim],
        "data": b_post_ln,
    }

    # 4. MLP projections:
    # gate_proj: [intermediate_dim, hidden_dim]
    b_gate, cpu_weights["gate_proj"] = pack_floats([intermediate_dim, hidden_dim])
    tensors[f"{pfx}.mlp.gate_proj.weight"] = {
        "dtype": dtype,
        "shape": [intermediate_dim, hidden_dim],
        "data": b_gate,
    }

    # up_proj: [intermediate_dim, hidden_dim]
    b_up, cpu_weights["up_proj"] = pack_floats([intermediate_dim, hidden_dim])
    tensors[f"{pfx}.mlp.up_proj.weight"] = {
        "dtype": dtype,
        "shape": [intermediate_dim, hidden_dim],
        "data": b_up,
    }

    # down_proj: [hidden_dim, intermediate_dim]
    b_down, cpu_weights["down_proj"] = pack_floats([hidden_dim, intermediate_dim])
    tensors[f"{pfx}.mlp.down_proj.weight"] = {
        "dtype": dtype,
        "shape": [hidden_dim, intermediate_dim],
        "data": b_down,
    }

    create_synthetic_safetensors_file(
        path,
        tensors=tensors,
        metadata={"format": "pt", "architecture": "LlamaForCausalLM"},
    )

    config_dict = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": hidden_dim,
        "intermediate_size": intermediate_dim,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_heads,
        "vocab_size": 64,
    }
    (path.parent / "config.json").write_text(json.dumps(config_dict, indent=2))

    return path, cpu_weights

