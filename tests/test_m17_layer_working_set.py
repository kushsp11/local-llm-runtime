"""M17 — Tests for LayerWorkingSet and Static vs Streamable residency."""
from __future__ import annotations

import pytest
from llmrt.execution.working_set import LayerWorkingSet, PrefetchState, TensorResidencyClass


def test_layer_working_set_structure():
    """Verify LayerWorkingSet properly tracks 7 core weights of a transformer layer."""
    ws = LayerWorkingSet(layer_id=3)
    assert ws.layer_id == 3
    assert len(ws.tensor_names) == 7
    assert ws.tensor_names["input_layernorm"] == "model.layers.3.input_layernorm.weight"
    assert ws.tensor_names["qkv"] == "model.layers.3.self_attn.qkv_proj.weight"
    assert ws.tensor_names["o_proj"] == "model.layers.3.self_attn.o_proj.weight"
    assert ws.tensor_names["post_attention_layernorm"] == "model.layers.3.post_attention_layernorm.weight"
    assert ws.tensor_names["gate_proj"] == "model.layers.3.mlp.gate_proj.weight"
    assert ws.tensor_names["up_proj"] == "model.layers.3.mlp.up_proj.weight"
    assert ws.tensor_names["down_proj"] == "model.layers.3.mlp.down_proj.weight"

    assert ws.prefetch_state == PrefetchState.NOT_REQUESTED
    assert not ws.is_ready


def test_residency_classes():
    """Verify distinction between STATIC and STREAMABLE tensors."""
    assert TensorResidencyClass.STATIC.value == "static"
    assert TensorResidencyClass.STREAMABLE.value == "streamable"
