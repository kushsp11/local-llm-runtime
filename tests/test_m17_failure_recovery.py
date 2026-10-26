"""M17 — Tests for Failure Recovery in Pipelined Scheduler."""
from __future__ import annotations

from unittest.mock import MagicMock
import pytest
from llmrt.execution.pipeline_scheduler import PipelineScheduler
from llmrt.models.manifest import ModelManifest, ModelConfig


def test_failure_recovery_on_staging_error():
    """Verify failed prefetch cleans up slots and records exception without hanging."""
    manifest = ModelManifest(
        model_name="dummy",
        architecture="llama",
        config=ModelConfig(model_type="llama", hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128),
        tensors=[],
    )
    mm = MagicMock()
    mm.device.capacity_bytes = 1024 * 1024
    mm.packed_registry = None
    mm.get_device_buffer.side_effect = RuntimeError("Simulated IO Failure")

    scheduler = PipelineScheduler(num_layers=2, manifest=manifest, memory_manager=mm)
    fut = scheduler.prefetch_layer(0)
    assert fut is not None

    with pytest.raises(RuntimeError, match="Simulated IO Failure"):
        fut.result()

    # Verify slot was released and inflight bytes reset
    assert scheduler.working_sets[0].inflight_bytes == 0
    assert scheduler._staging_slots["STAGING_A"] is None

    scheduler.close()
