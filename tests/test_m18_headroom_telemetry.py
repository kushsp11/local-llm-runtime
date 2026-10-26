"""M18 — Unit Tests for Dynamic Headroom Telemetry and Budget Bounds."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
import pytest

from llmrt.execution.pipeline_scheduler import PipelineScheduler, HeadroomTelemetry
from llmrt.models.manifest import ModelManifest, ModelConfig, TensorMetadata, TensorLocation


def test_headroom_telemetry_calculation():
    """Verify HeadroomTelemetry accurately separates static vs streamable bytes and calculates ratio."""
    loc = TensorLocation(file_path=Path("dummy.safetensors"), offset=0, length=1024)
    # Static embedding and norm
    tensors = [
        TensorMetadata(name="model.embed_tokens.weight", shape=(100, 64), dtype="float32", nbytes=25600, location=loc),
        TensorMetadata(name="model.norm.weight", shape=(64,), dtype="float32", nbytes=256, location=loc),
        # Layer 0 weights
        TensorMetadata(name="model.layers.0.input_layernorm.weight", shape=(64,), dtype="float32", nbytes=256, location=loc),
        TensorMetadata(name="model.layers.0.self_attn.qkv_proj.weight", shape=(192, 64), dtype="float32", nbytes=49152, location=loc),
        TensorMetadata(name="model.layers.0.self_attn.o_proj.weight", shape=(64, 64), dtype="float32", nbytes=16384, location=loc),
        TensorMetadata(name="model.layers.0.post_attention_layernorm.weight", shape=(64,), dtype="float32", nbytes=256, location=loc),
        TensorMetadata(name="model.layers.0.mlp.gate_proj.weight", shape=(128, 64), dtype="float32", nbytes=32768, location=loc),
        TensorMetadata(name="model.layers.0.mlp.up_proj.weight", shape=(128, 64), dtype="float32", nbytes=32768, location=loc),
        TensorMetadata(name="model.layers.0.mlp.down_proj.weight", shape=(64, 128), dtype="float32", nbytes=32768, location=loc),
    ]
    manifest = ModelManifest(
        model_name="dummy",
        architecture="llama",
        config=ModelConfig(model_type="llama", hidden_size=64, num_hidden_layers=1, num_attention_heads=2, intermediate_size=128),
        tensors=tensors,
    )
    mm = MagicMock()
    mm.packed_registry = None

    # Case 1: Ample memory (capacity = 1 MB = 1,048,576 bytes)
    s_ample = PipelineScheduler(
        num_layers=1,
        manifest=manifest,
        memory_manager=mm,
        weight_budget_bytes=1024 * 1024,
        mode="adaptive",
    )
    telem_ample = s_ample.headroom_telemetry
    assert telem_ample.static_bytes == 25856
    assert telem_ample.layer_working_set_bytes == 164352
    assert telem_ample.can_double_buffer is True
    assert telem_ample.effective_mode == "PIPELINED_DOUBLE_BUFFER"
    s_ample.close()

    # Case 2: Constrained memory where headroom < 2x layer working set
    s_tight = PipelineScheduler(
        num_layers=1,
        manifest=manifest,
        memory_manager=mm,
        weight_budget_bytes=200000,
        mode="adaptive",
    )
    telem_tight = s_tight.headroom_telemetry
    assert telem_tight.static_bytes == 25856
    assert telem_tight.can_double_buffer is False
    assert telem_tight.effective_mode == "SYNCHRONOUS_SAFE"
    s_tight.close()
