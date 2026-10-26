"""Multi-layer decoder fixture and graph builder for M5.

Creates deterministic Safetensors fixtures with independent weights
per layer (model.layers.L.*) and a real ExecutionGraph spanning all layers.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

from llmrt.execution.graph import ExecutionGraph
from llmrt.execution.planner import ExecutionPlan, ExecutionPlanner


def create_multi_layer_decoder_fixture(
    path: Path,
    num_layers: int = 2,
    hidden_dim: int = 32,
    intermediate_dim: int = 64,
    num_heads: int = 2,
    dtype: str = "F32",
    base_seed: int = 42,
) -> tuple[Path, dict[int, dict[str, Any]]]:
    """Create a multi-layer LLaMA-style Safetensors fixture with real float weights.

    Each layer L receives independent deterministic weights derived from
    base_seed + L*100 to ensure full layer isolation.

    Returns
    -------
    (path, cpu_weights_per_layer)
        cpu_weights_per_layer[layer_idx][weight_name] = nested float list
    """
    from tests.fixtures import create_synthetic_safetensors_file, generate_deterministic_floats
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, dict[str, Any]] = {}
    cpu_weights: dict[int, dict[str, Any]] = {}

    TENSOR_NAMES = [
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

    for layer_idx in range(num_layers):
        pfx = f"model.layers.{layer_idx}"
        layer_seed = base_seed + layer_idx * 100
        cpu_weights[layer_idx] = {}
        curr_seed = layer_seed

        for sub_name, key, shape_fn in TENSOR_NAMES:
            shape = shape_fn(hidden_dim, intermediate_dim)
            num_el = 1
            for s in shape:
                num_el *= s
            fl_list = generate_deterministic_floats(num_el, seed=curr_seed)
            curr_seed += 1
            raw_bytes = struct.pack(f"{num_el}f", *fl_list)

            full_name = f"{pfx}.{sub_name}"
            tensors[full_name] = {"dtype": dtype, "shape": shape, "data": raw_bytes}

            if len(shape) == 1:
                cpu_weights[layer_idx][key] = fl_list
            elif len(shape) == 2:
                rows, cols = shape
                cpu_weights[layer_idx][key] = [
                    fl_list[r * cols:(r + 1) * cols] for r in range(rows)
                ]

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
        "vocab_size": 64,
    }
    (path.parent / "config.json").write_text(json.dumps(config, indent=2))

    return path, cpu_weights


# ---------------------------------------------------------------------------
# Per-layer weight tensor names (in dependency order)
# ---------------------------------------------------------------------------
LAYER_WEIGHT_NAMES = [
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
]

ATTN_WEIGHT_NAMES = [
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
]

ATTN_WEIGHT_NAMES_PACKED = [
    "input_layernorm.weight",
    "self_attn.qkv_proj.weight",
    "self_attn.o_proj.weight",
]

MLP_WEIGHT_NAMES = [
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
]


def build_multi_layer_graph(
    num_layers: int,
    hidden_dim: int,
    packed_qkv: bool = False,
    is_moe: bool = False,
    moe_schema: str = "dense",
) -> ExecutionGraph:
    """Build a real ExecutionGraph for a multi-layer decoder.

    Each layer contains:
      layer_L_attn  (input_layernorm + QKV/packed_QKV + RoPE + Attention + o_proj + residual)
      layer_L_mlp   (post_attention_layernorm + dense/MoE router + residual)

    Layer dependencies:
      layer_L_mlp → layer_(L+1)_attn  (output of layer L feeds next layer's input)

    The graph respects actual tensor dependencies without bypassing the planner.
    """
    graph = ExecutionGraph(name=f"multi_layer_{num_layers}L_{hidden_dim}D")

    # Model-level input node
    graph.add_node(
        "model_input",
        inputs=[],
        outputs=["hidden_0"],
        metadata={"type": "input"},
    )

    attn_weight_list = ATTN_WEIGHT_NAMES_PACKED if packed_qkv else ATTN_WEIGHT_NAMES

    if is_moe:
        gate_tensor = "block_sparse_moe.gate.weight" if "mixtral" in moe_schema else "mlp.gate.weight"
        mlp_weight_list = ["post_attention_layernorm.weight", gate_tensor]
    else:
        mlp_weight_list = MLP_WEIGHT_NAMES

    for L in range(num_layers):
        pfx = f"model.layers.{L}"

        # Attention block weights used by this node
        attn_inputs = [f"{pfx}.{w}" for w in attn_weight_list] + [f"hidden_{L}"]
        attn_outputs = [f"attn_out_{L}", f"residual_1_{L}"]
        attn_deps = ["model_input"] if L == 0 else [f"layer_{L-1}_mlp"]

        graph.add_node(
            f"layer_{L}_attn",
            inputs=attn_inputs,
            outputs=attn_outputs,
            dependencies=attn_deps,
            metadata={"type": "attention", "layer": L},
        )

        # MLP block weights used by this node
        mlp_inputs = [f"{pfx}.{w}" for w in mlp_weight_list] + [f"residual_1_{L}"]
        mlp_outputs = [f"hidden_{L+1}", f"layer_{L}_out"]
        mlp_deps = [f"layer_{L}_attn"]

        graph.add_node(
            f"layer_{L}_mlp",
            inputs=mlp_inputs,
            outputs=mlp_outputs,
            dependencies=mlp_deps,
            metadata={"type": "mlp", "layer": L},
        )

    # Model output node
    graph.add_node(
        "model_output",
        inputs=[f"hidden_{num_layers}"],
        outputs=["final_output"],
        dependencies=[f"layer_{num_layers-1}_mlp"],
        metadata={"type": "output"},
    )

    graph.validate()
    return graph


def build_execution_plan(graph: ExecutionGraph) -> ExecutionPlan:
    """Build a validated ExecutionPlan from a multi-layer graph."""
    return ExecutionPlanner.create_plan(graph)


def layer_weight_names_for(layer_idx: int) -> list[str]:
    """Return full tensor names for a given layer index."""
    pfx = f"model.layers.{layer_idx}"
    return [f"{pfx}.{w}" for w in LAYER_WEIGHT_NAMES]


def cpu_multi_layer_reference(
    x: list[list[float]],
    cpu_weights_per_layer: dict[int, dict[str, Any]],
    num_layers: int,
    num_heads: int,
    eps: float = 1e-5,
    theta: float = 10000.0,
) -> tuple[list[list[float]], list[list[list[float]]]]:
    """Compute complete multi-layer decoder on CPU for reference comparison.

    Parameters
    ----------
    x : list[list[float]]
        Input sequence [seq_len, hidden_dim].
    cpu_weights_per_layer : dict
        cpu_weights_per_layer[L] has weight dict for layer L.
    num_layers : int
        Number of layers to execute sequentially.
    num_heads : int
        Number of attention heads.

    Returns
    -------
    (final_output, list_of_layer_outputs)
        final_output: [seq_len, hidden_dim]
        list_of_layer_outputs: list of [seq_len, hidden_dim] for each layer
    """
    from llmrt.execution.operators import CPUReferenceMath

    current = x
    layer_outputs: list[list[list[float]]] = []
    for L in range(num_layers):
        current = CPUReferenceMath.decoder_layer(
            current,
            cpu_weights_per_layer[L],
            eps=eps,
            num_heads=num_heads,
            theta=theta,
            is_placeholder=False,
        )
        layer_outputs.append(current)
    return current, layer_outputs

