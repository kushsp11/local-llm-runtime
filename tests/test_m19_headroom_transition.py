"""M19 — Adaptive Headroom Mode Transition with Quantization.

Validates that INT4 working set reduction unlocks double-buffering under tight budgets
where FP16 was forced to fallback to synchronous safe execution.
"""
from __future__ import annotations

from pathlib import Path
import pytest

from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.execution.pipeline_scheduler import PipelineScheduler
from llmrt.memory.manager import MemoryManager
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.device.manager import DeviceMemoryManager
from llmrt.device.apple import AppleSiliconDeviceBackend
from llmrt.models.packed_tensors import PackedWeightRegistry

LLAMA_PATH = Path("models/Llama-3.2-3B-Instruct")


def test_headroom_transition_under_1gb_budget() -> None:
    if not LLAMA_PATH.exists():
        pytest.skip("Llama 3.2 3B model not available")

    manifest = SafetensorsParser.parse_directory(LLAMA_PATH)
    packed_registry = PackedWeightRegistry()
    packed_registry.auto_register_qkv_layers(manifest)

    budget_1gb = 1024 * 1024 * 1024
    kv_budget = 4 * 1024 * 1024

    store = AsyncTensorStore(LLAMA_PATH, manifest=manifest)
    device_mgr = DeviceMemoryManager(backend=AppleSiliconDeviceBackend(), capacity_bytes=budget_1gb)
    memory_mgr = MemoryManager(
        store=store,
        ram_budget_bytes=2 * 1024**3,
        manifest=manifest,
        device_manager=device_mgr,
        packed_registry=packed_registry,
    )

    # 1. FP16 under 1 GB: R < 2.0, double buffer blocked, falls back to SYNCHRONOUS_SAFE
    sched_fp16 = PipelineScheduler(
        num_layers=manifest.config.num_hidden_layers,
        manifest=manifest,
        memory_manager=memory_mgr,
        weight_budget_bytes=budget_1gb,
        kv_budget_bytes=kv_budget,
        mode="adaptive",
        quantize_weights=False,
    )
    ht_fp16 = sched_fp16.headroom_telemetry
    assert ht_fp16.headroom_ratio < 2.0
    assert not ht_fp16.can_double_buffer
    assert ht_fp16.effective_mode == "SYNCHRONOUS_SAFE"

    # 2. INT4 under 1 GB: R >= 2.0, double buffer viable, transitions to PIPELINED_DOUBLE_BUFFER
    sched_int4 = PipelineScheduler(
        num_layers=manifest.config.num_hidden_layers,
        manifest=manifest,
        memory_manager=memory_mgr,
        weight_budget_bytes=budget_1gb,
        kv_budget_bytes=kv_budget,
        mode="adaptive",
        quantize_weights=True,
        quant_bits=4,
        quant_group_size=64,
    )
    ht_int4 = sched_int4.headroom_telemetry
    assert ht_int4.headroom_ratio >= 2.0
    assert ht_int4.can_double_buffer
    assert ht_int4.effective_mode == "PIPELINED_DOUBLE_BUFFER"
    assert ht_int4.layer_working_set_bytes < 56 * 1024 * 1024
