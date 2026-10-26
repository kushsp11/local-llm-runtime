"""M18 — Unit Tests for Adaptive Mode Switching."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
import pytest

from llmrt.execution.pipeline_scheduler import PipelineScheduler
from llmrt.execution.working_set import PrefetchState
from llmrt.models.manifest import ModelManifest, ModelConfig, TensorMetadata, TensorLocation


def test_adaptive_switching_defers_prefetch_when_headroom_insufficient():
    """Verify that when available headroom is insufficient, prefetch is deferred and recorded."""
    loc = TensorLocation(file_path=Path("dummy.safetensors"), offset=0, length=1024)
    tensors = [
        TensorMetadata(name="model.embed_tokens.weight", shape=(100, 64), dtype="float32", nbytes=50000, location=loc),
        TensorMetadata(name="model.layers.0.self_attn.qkv_proj.weight", shape=(192, 64), dtype="float32", nbytes=40000, location=loc),
        TensorMetadata(name="model.layers.1.self_attn.qkv_proj.weight", shape=(192, 64), dtype="float32", nbytes=40000, location=loc),
    ]
    manifest = ModelManifest(
        model_name="dummy",
        architecture="llama",
        config=ModelConfig(model_type="llama", hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128),
        tensors=tensors,
    )
    mm = MagicMock()
    mm.packed_registry = None

    # Budget = 100,000 bytes.
    # Static = 50,000.
    # Available streamable headroom = 50,000.
    # Layer working set = 40,000.
    # Required for double buffer = 80,000 > 50,000!
    # can_double_buffer is FALSE.
    scheduler = PipelineScheduler(
        num_layers=2,
        manifest=manifest,
        memory_manager=mm,
        weight_budget_bytes=100000,
        mode="adaptive",
    )
    assert scheduler.headroom_telemetry.can_double_buffer is False

    # Calling prefetch_layer(1) should be safely deferred without launching background IO
    fut = scheduler.prefetch_layer(1)
    assert fut is None
    assert scheduler.working_sets[1].prefetch_state == PrefetchState.DEFERRED
    assert scheduler.stats["deferred_prefetches"] == 1
    scheduler.close()


def test_adaptive_switching_enables_prefetch_when_headroom_ample():
    """Verify that when headroom accommodates >= 2x layer working set, prefetch is launched."""
    loc = TensorLocation(file_path=Path("dummy.safetensors"), offset=0, length=1024)
    tensors = [
        TensorMetadata(name="model.embed_tokens.weight", shape=(100, 64), dtype="float32", nbytes=50000, location=loc),
        TensorMetadata(name="model.layers.0.self_attn.qkv_proj.weight", shape=(192, 64), dtype="float32", nbytes=40000, location=loc),
        TensorMetadata(name="model.layers.1.self_attn.qkv_proj.weight", shape=(192, 64), dtype="float32", nbytes=40000, location=loc),
    ]
    manifest = ModelManifest(
        model_name="dummy",
        architecture="llama",
        config=ModelConfig(model_type="llama", hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128),
        tensors=tensors,
    )
    mm = MagicMock()
    mm.packed_registry = None

    # Budget = 200,000 bytes.
    # Static = 50,000.
    # Headroom = 150,000 >= 80,000 (2x layer).
    # can_double_buffer is TRUE.
    scheduler = PipelineScheduler(
        num_layers=2,
        manifest=manifest,
        memory_manager=mm,
        weight_budget_bytes=200000,
        mode="adaptive",
    )
    assert scheduler.headroom_telemetry.can_double_buffer is True

    fut = scheduler.prefetch_layer(1)
    assert fut is not None
    assert scheduler.stats["total_prefetches"] == 1
    scheduler.close()
