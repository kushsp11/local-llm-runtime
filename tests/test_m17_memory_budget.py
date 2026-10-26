"""M17 — Tests for Memory Budget Invariants under Pipelining."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
import pytest
from llmrt.execution.pipeline_scheduler import PipelineScheduler
from llmrt.models.manifest import ModelManifest, ModelConfig, TensorMetadata, TensorLocation


def test_memory_budget_tracking():
    """Verify scheduler computes working set sizes and budget invariants."""
    loc = TensorLocation(file_path=Path("dummy.safetensors"), offset=0, length=256)
    tensors = [
        TensorMetadata(name="model.layers.0.input_layernorm.weight", shape=(64,), dtype="float32", nbytes=256, location=loc),
        TensorMetadata(name="model.layers.0.self_attn.qkv_proj.weight", shape=(192, 64), dtype="float32", nbytes=49152, location=loc),
    ]
    manifest = ModelManifest(
        model_name="dummy",
        architecture="llama",
        config=ModelConfig(model_type="llama", hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128),
        tensors=tensors,
    )
    mm = MagicMock()
    mm.device.capacity_bytes = 1024 * 1024
    mm.packed_registry = None

    scheduler = PipelineScheduler(num_layers=2, manifest=manifest, memory_manager=mm)
    ws0 = scheduler.working_sets[0]
    assert ws0.logical_bytes >= 49152 + 256
    scheduler.close()
