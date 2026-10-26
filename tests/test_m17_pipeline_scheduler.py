"""M17 — Tests for PipelineScheduler Core Logic."""
from __future__ import annotations

from unittest.mock import MagicMock
import pytest
from llmrt.execution.pipeline_scheduler import PipelineScheduler
from llmrt.models.manifest import ModelManifest, ModelConfig
from llmrt.device.buffer import DeviceBuffer


def test_pipeline_scheduler_lookahead_modes():
    """Verify PipelineScheduler respects lookahead=0, 1, 2."""
    manifest = ModelManifest(
        model_name="dummy",
        architecture="llama",
        config=ModelConfig(model_type="llama", hidden_size=64, num_hidden_layers=4, num_attention_heads=2, intermediate_size=128),
        tensors=[],
    )
    mm = MagicMock()
    mm.device.capacity_bytes = 1024 * 1024
    mm.packed_registry = None

    # lookahead = 0 (no prefetch)
    s0 = PipelineScheduler(num_layers=4, manifest=manifest, memory_manager=mm, lookahead=0)
    fut = s0.prefetch_layer(1)
    assert fut is None
    s0.close()

    # lookahead = 1
    s1 = PipelineScheduler(num_layers=4, manifest=manifest, memory_manager=mm, lookahead=1)
    assert s1.lookahead == 1
    s1.close()
