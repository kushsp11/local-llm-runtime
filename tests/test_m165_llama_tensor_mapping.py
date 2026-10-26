"""M16.5 — Tests for Llama 3.2 3B Tensor Mapping and Packed QKV Registration."""
from __future__ import annotations

from pathlib import Path
import pytest
from safetensors import safe_open

from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.models.packed_tensors import PackedWeightRegistry
from llmrt.storage.async_tensor_store import AsyncTensorStore

LLAMA_PATH = Path("models/Llama-3.2-3B-Instruct")
requires_llama = pytest.mark.skipif(
    not LLAMA_PATH.exists(),
    reason=f"Requires Llama 3.2 3B model at {LLAMA_PATH}",
)


@requires_llama
def test_tensor_mapping_and_raw_safetensors_verification():
    """Verify representative tensors against raw Safetensors data."""
    manifest = SafetensorsParser.parse_directory(LLAMA_PATH)
    store = AsyncTensorStore(LLAMA_PATH, manifest=manifest)

    representative_keys = [
        "model.embed_tokens.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.norm.weight",
    ]

    for key in representative_keys:
        meta = manifest.get_tensor(key)
        assert meta is not None, f"Tensor {key} missing from manifest"
        loaded_bytes = store._sync_read(meta)
        assert len(loaded_bytes) == meta.nbytes

        with safe_open(meta.location.file_path, framework="numpy") as s_f:
            ref_slice = s_f.get_slice(key)
            ref_bytes = ref_slice[:].tobytes()
            assert loaded_bytes == ref_bytes, f"Bytes mismatch for {key}"


@requires_llama
def test_packed_qkv_auto_registration():
    """Verify that PackedWeightRegistry correctly packs Q, K, and V projections."""
    manifest = SafetensorsParser.parse_directory(LLAMA_PATH)
    registry = PackedWeightRegistry()
    registered = registry.auto_register_qkv_layers(manifest)

    assert len(registered) == 28, f"Expected 28 packed layers, got {len(registered)}"
    for L in range(28):
        name = f"model.layers.{L}.self_attn.qkv_proj.weight"
        p_meta = registry.get(name)
        assert p_meta is not None
        assert p_meta.shape == (5120, 3072)
        assert p_meta.source_tensor_names == (
            f"model.layers.{L}.self_attn.q_proj.weight",
            f"model.layers.{L}.self_attn.k_proj.weight",
            f"model.layers.{L}.self_attn.v_proj.weight",
        )
