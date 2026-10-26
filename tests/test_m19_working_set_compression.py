"""M19 — Working Set Compression Tests.

Validates that layer working sets shrink by >= 3.5x when INT4 quantization is active.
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
SMOL_PATH = Path("models/SmolLM2-135M")


def test_llama_working_set_compression() -> None:
    if not LLAMA_PATH.exists():
        pytest.skip("Llama 3.2 3B model not available")

    manifest = SafetensorsParser.parse_directory(LLAMA_PATH)
    packed_registry = PackedWeightRegistry()
    packed_registry.auto_register_qkv_layers(manifest)

    store = AsyncTensorStore(LLAMA_PATH, manifest=manifest)
    device_mgr = DeviceMemoryManager(backend=AppleSiliconDeviceBackend(), capacity_bytes=2 * 1024**3)
    memory_mgr = MemoryManager(
        store=store,
        ram_budget_bytes=2 * 1024**3,
        manifest=manifest,
        device_manager=device_mgr,
        packed_registry=packed_registry,
    )

    # 1. Standard unquantized scheduler
    sched_fp16 = PipelineScheduler(
        num_layers=manifest.config.num_hidden_layers,
        manifest=manifest,
        memory_manager=memory_mgr,
        quantize_weights=False,
    )
    ws_fp16 = sched_fp16.working_sets[0].logical_bytes

    # 2. INT4 quantized scheduler
    sched_int4 = PipelineScheduler(
        num_layers=manifest.config.num_hidden_layers,
        manifest=manifest,
        memory_manager=memory_mgr,
        quantize_weights=True,
        quant_bits=4,
        quant_group_size=64,
    )
    ws_int4 = sched_int4.working_sets[0].logical_bytes

    compression_ratio = ws_fp16 / ws_int4
    print(f"Llama 3.2 3B: FP16={ws_fp16 / 1024**2:.1f}MB, INT4={ws_int4 / 1024**2:.1f}MB, Ratio={compression_ratio:.2f}x")

    assert ws_fp16 > 190 * 1024 * 1024
    assert ws_int4 < 56 * 1024 * 1024
    assert compression_ratio >= 3.5
