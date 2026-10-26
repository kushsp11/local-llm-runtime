"""M6 — Causal LM Model Fixture Builder.

Generates realistic LLaMA-style Safetensors fixtures with:
- model.embed_tokens.weight  [vocab_size, hidden_dim]
- model.layers.L.*           [9 tensors per layer]
- model.norm.weight          [hidden_dim]
- lm_head.weight             [vocab_size, hidden_dim]

And returns complete Python nested weights for CPU reference validation.
"""
from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any

# 9 weight tensors per decoder layer (LLaMA style)
LAYER_TENSOR_SPECS = [
    ("input_layernorm.weight", "input_layernorm", lambda h, i: [h]),
    ("self_attn.q_proj.weight", "q_proj", lambda h, i: [h, h]),
    ("self_attn.k_proj.weight", "k_proj", lambda h, i: [h, h]),
    ("self_attn.v_proj.weight", "v_proj", lambda h, i: [h, h]),
    ("self_attn.o_proj.weight", "o_proj", lambda h, i: [h, h]),
    ("post_attention_layernorm.weight", "post_attention_layernorm", lambda h, i: [h]),
    ("mlp.gate_proj.weight", "gate_proj", lambda h, i: [i, h]),
    ("mlp.up_proj.weight", "up_proj", lambda h, i: [i, h]),
    ("mlp.down_proj.weight", "down_proj", lambda h, i: [h, i]),
]


def create_causal_lm_fixture(
    path: Path,
    num_layers: int = 2,
    hidden_dim: int = 32,
    intermediate_dim: int = 64,
    num_heads: int = 2,
    vocab_size: int = 32,
    dtype: str = "F32",
    base_seed: int = 42,
) -> tuple[Path, dict[str, Any]]:
    """Create a complete LLaMA Causal LM Safetensors fixture.

    Parameters
    ----------
    path : Path
        Destination .safetensors path.
    num_layers : int
        Number of decoder layers (e.g. 2 or 4).
    hidden_dim : int
        Model hidden dimension.
    intermediate_dim : int
        MLP intermediate dimension.
    num_heads : int
        Number of attention heads.
    vocab_size : int
        Vocabulary size.
    dtype : str
        Float datatype (default F32).
    base_seed : int
        Base seed for deterministic float generation.

    Returns
    -------
    (path, cpu_weights)
        cpu_weights contains:
          - embed_tokens: [vocab_size, hidden_dim]
          - layers: dict of {L: {weight_name: values}}
          - norm: [hidden_dim]
          - lm_head: [vocab_size, hidden_dim]
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    from tests.fixtures import create_synthetic_safetensors_file, generate_deterministic_floats

    tensors: dict[str, dict[str, Any]] = {}
    cpu_weights: dict[str, Any] = {
        "layers": {},
    }

    curr_seed = base_seed

    def _pack(shape: list[int]) -> tuple[bytes, Any]:
        nonlocal curr_seed
        num_el = 1
        for s in shape:
            num_el *= s
        fl_list = generate_deterministic_floats(num_el, seed=curr_seed)
        curr_seed += 1
        raw = struct.pack(f"{num_el}f", *fl_list)
        if len(shape) == 1:
            nested = fl_list
        elif len(shape) == 2:
            r, c = shape
            nested = [fl_list[i * c : (i + 1) * c] for i in range(r)]
        else:
            nested = fl_list
        return raw, nested

    # 1. model.embed_tokens.weight: [vocab_size, hidden_dim]
    emb_bytes, emb_nested = _pack([vocab_size, hidden_dim])
    tensors["model.embed_tokens.weight"] = {
        "dtype": dtype,
        "shape": [vocab_size, hidden_dim],
        "data": emb_bytes,
    }
    cpu_weights["embed_tokens"] = emb_nested

    # 2. Decoder layers 0..num_layers-1
    for L in range(num_layers):
        pfx = f"model.layers.{L}"
        cpu_weights["layers"][L] = {}
        for sub_name, key, shape_fn in LAYER_TENSOR_SPECS:
            shape = shape_fn(hidden_dim, intermediate_dim)
            raw_b, nested = _pack(shape)
            full_name = f"{pfx}.{sub_name}"
            tensors[full_name] = {
                "dtype": dtype,
                "shape": shape,
                "data": raw_b,
            }
            cpu_weights["layers"][L][key] = nested

    # 3. Final model.norm.weight: [hidden_dim]
    norm_bytes, norm_nested = _pack([hidden_dim])
    tensors["model.norm.weight"] = {
        "dtype": dtype,
        "shape": [hidden_dim],
        "data": norm_bytes,
    }
    cpu_weights["norm"] = norm_nested

    # 4. lm_head.weight: [vocab_size, hidden_dim]
    head_bytes, head_nested = _pack([vocab_size, hidden_dim])
    tensors["lm_head.weight"] = {
        "dtype": dtype,
        "shape": [vocab_size, hidden_dim],
        "data": head_bytes,
    }
    cpu_weights["lm_head"] = head_nested

    create_synthetic_safetensors_file(
        path,
        tensors=tensors,
        metadata={"format": "pt", "architecture": "LlamaForCausalLM"},
    )

    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_dim,
        "intermediate_size": intermediate_dim,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_heads,
        "vocab_size": vocab_size,
        "tie_word_embeddings": False,
    }
    (path.parent / "config.json").write_text(json.dumps(config, indent=2))

    return path, cpu_weights
