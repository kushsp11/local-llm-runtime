"""M14 Tests: Memory Hierarchy Integration, Eviction, Reload, & Determinism."""
from pathlib import Path
import pytest

from llmrt.device import is_apple_silicon_available
from llmrt.execution.causal_lm import CausalLM
from llmrt.models.packed_tensors import PackedWeightRegistry
from llmrt.models.safetensors_parser import SafetensorsParser

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware",
)


@requires_apple_silicon
def test_packed_qkv_memory_hierarchy_integration():
    model_dir = Path("models/SmolLM2-135M")
    lm = CausalLM.from_pretrained(
        model_dir,
        device_capacity_bytes=512 * 1024 * 1024,
        qkv_mode="fused",
    )

    mm = lm.memory_manager
    assert mm.packed_registry is not None
    assert len(mm.packed_registry.registered_names) == 30

    # Demand load packed buffer for layer 0
    p_name = "model.layers.0.self_attn.qkv_proj.weight"
    buf = mm.get_device_buffer(p_name)
    assert buf.is_resident
    assert buf.size_bytes == 1105920
    assert mm.device.is_resident(p_name)


@requires_apple_silicon
def test_constrained_memory_eviction_and_reload():
    model_dir = Path("models/SmolLM2-135M")
    # Constrain weight budget to 80MB (each layer is ~9MB, model is ~270MB total)
    lm = CausalLM.from_pretrained(
        model_dir,
        device_capacity_bytes=80 * 1024 * 1024,
        kv_budget_bytes=150 * 1024,
        qkv_mode="fused",
    )

    prompt = "The quick brown fox jumps over the lazy dog."
    runs = []
    for _ in range(3):
        lm.reset()
        toks = lm.generate(prompt, max_new_tokens=8, add_bos=False)
        runs.append(toks)

    assert runs[0] == runs[1] == runs[2]
    mem = lm.memory_stats
    assert mem["weights_resident_bytes"] <= 84 * 1024 * 1024
    assert mem["kv_resident_bytes"] <= 150 * 1024 + 16384
