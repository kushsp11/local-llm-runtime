"""M17 — Tests for Double-Buffered Staging Slots (STAGING_A, STAGING_B)."""
from __future__ import annotations

from unittest.mock import MagicMock
import pytest
from llmrt.execution.pipeline_scheduler import PipelineScheduler
from llmrt.models.manifest import ModelManifest, ModelConfig


def test_staging_buffer_slots_alternation():
    """Verify STAGING_A and STAGING_B allocate, alternate, and release properly."""
    manifest = ModelManifest(
        model_name="dummy",
        architecture="llama",
        config=ModelConfig(
            model_type="llama",
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=256,
        ),
        tensors=[],
    )
    mm = MagicMock()
    mm.device.capacity_bytes = 1024 * 1024 * 1024
    mm.packed_registry = None

    scheduler = PipelineScheduler(num_layers=4, manifest=manifest, memory_manager=mm)

    # Layer 0 acquires STAGING_A
    s0 = scheduler._acquire_staging_slot(0)
    assert s0 == "STAGING_A"

    # Layer 1 acquires STAGING_B
    s1 = scheduler._acquire_staging_slot(1)
    assert s1 == "STAGING_B"

    # Release Layer 0 slot
    scheduler._release_staging_slot(0)

    # Layer 2 can acquire STAGING_A
    s2 = scheduler._acquire_staging_slot(2)
    assert s2 == "STAGING_A"

    scheduler.close()
