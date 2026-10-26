"""M18 — Unit Tests for Dynamic Budget Gatekeeper."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
import pytest

from llmrt.execution.pipeline_scheduler import PipelineScheduler
from llmrt.execution.working_set import PrefetchState
from llmrt.models.manifest import ModelManifest, ModelConfig, TensorMetadata, TensorLocation


def test_budget_gatekeeper_intercepts_overflow():
    """Verify that budget gatekeeper defers prefetch if device cache cannot hold buffer without active eviction."""
    loc = TensorLocation(file_path=Path("dummy.safetensors"), offset=0, length=1024)
    tensors = [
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

    # Simulate device manager with real cache fields
    dev_mgr = MagicMock()
    dev_mgr.capacity_bytes = 70000
    cache = MagicMock()
    cache.capacity_bytes = 70000
    cache._used = 50000
    cache._buffers = {"layer0": MagicMock(size_bytes=40000, is_pinned=True, is_in_flight=False)}
    dev_mgr.cache = cache
    mm.device = dev_mgr

    scheduler = PipelineScheduler(
        num_layers=2,
        manifest=manifest,
        memory_manager=mm,
        weight_budget_bytes=70000,
        mode="pipelined",  # Even under forced pipelined mode, gatekeeper protects against active eviction
    )

    # used (50,000) + ws.logical (40,000) = 90,000 > 70,000
    # unpinned = 50,000 - 40,000 = 10,000 < 40,000
    # Cannot fit without evicting pinned layer!
    fut = scheduler.prefetch_layer(1)
    assert fut is None
    assert scheduler.working_sets[1].prefetch_state == PrefetchState.DEFERRED
    assert scheduler.stats["deferred_prefetches"] == 1
    scheduler.close()
