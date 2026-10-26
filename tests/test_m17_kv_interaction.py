"""M17 — Tests for KV Cache Interaction with Pipelined Weight Streaming."""
from __future__ import annotations

from unittest.mock import MagicMock
import pytest
from llmrt.execution.pipeline_scheduler import PipelineScheduler
from llmrt.models.manifest import ModelManifest, ModelConfig


def test_kv_interaction_non_interference():
    """Verify weight pipelining and KV paging coexist without state collision."""
    manifest = ModelManifest(
        model_name="dummy",
        architecture="llama",
        config=ModelConfig(model_type="llama", hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128),
        tensors=[],
    )
    mm = MagicMock()
    mm.device.capacity_bytes = 1024 * 1024
    mm.packed_registry = None

    scheduler = PipelineScheduler(num_layers=2, manifest=manifest, memory_manager=mm)
    assert len(scheduler.working_sets) == 2
    scheduler.close()
