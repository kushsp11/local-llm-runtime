"""M17 — Tests for Temporal Overlap Trace Generation."""
from __future__ import annotations

from unittest.mock import MagicMock
import time
import pytest
from llmrt.execution.pipeline_scheduler import PipelineScheduler
from llmrt.models.manifest import ModelManifest, ModelConfig


def test_temporal_overlap_trace_accounting():
    """Verify record_layer_execution calculates prefetch overlap correctly."""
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
    ws = scheduler.working_sets[0]
    ws.timestamps.load_start = 10.0
    ws.timestamps.load_complete = 10.5
    ws.timestamps.request_time = 9.9

    # Case: Prefetch completed before compute ended (10.5 <= 11.0)
    trace = scheduler.record_layer_execution(
        layer_id=0,
        compute_start=10.2,
        compute_end=11.0,
        wait_ms=0.1,
        resident_before=1000,
        resident_after=2000,
    )

    assert trace.prefetch_ready_before_compute_end is True
    assert trace.prefetch_wait_ms == 0.1
    assert scheduler.stats["useful_prefetches"] == 1
    assert scheduler.stats["fully_hidden_prefetches"] == 1

    scheduler.close()
