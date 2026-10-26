"""Tests for model format and architecture compatibility checks.

Verifies:
1. GGUF format validation and rejection with clear guidance.
2. Hybrid Linear Attention (linear_attn / SSM) validation and rejection.
3. Multi-prefix resilience (language_model.model.layers. and model.layers.).
4. Model discovery support tags.
"""
import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock

from llmrt.execution.causal_lm import CausalLM
from llmrt.execution.operators import OperatorError
from llmrt.models.manifest import TensorMetadata, TensorLocation
from llmrt.models.packed_tensors import PackedWeightRegistry
from llmrt.server.model_discovery import discover_local_models


def test_gguf_validation_in_causal_lm(tmp_path: Path):
    """GGUF-only directories should be caught with a clear ValueError."""
    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"GGUF" + b"\x00" * 100)

    with pytest.raises(ValueError, match="GGUF binary format"):
        CausalLM.from_pretrained(tmp_path)


def test_hybrid_linear_attn_validation_in_causal_lm(tmp_path: Path):
    """Models with hybrid linear_attention layers should be caught with OperatorError."""
    fake_sf = tmp_path / "model.safetensors"
    fake_sf.write_bytes(b"\x00" * 100)
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "layer_types": ["linear_attention", "full_attention"]
        }
    }))

    with pytest.raises(OperatorError, match="hybrid Linear Attention"):
        CausalLM.from_pretrained(tmp_path)


def test_model_discovery_marks_unsupported(tmp_path: Path):
    """discover_local_models should mark GGUF and linear_attn models as unsupported."""
    gguf_dir = tmp_path / "my_gguf_model"
    gguf_dir.mkdir()
    (gguf_dir / "weights.gguf").write_bytes(b"GGUF" + b"\x00" * 50)

    linear_dir = tmp_path / "my_linear_model"
    linear_dir.mkdir()
    (linear_dir / "model.safetensors").write_bytes(b"\x00" * 50)
    (linear_dir / "config.json").write_text(json.dumps({
        "architectures": ["HybridModel"],
        "layer_types": ["linear_attention"]
    }))

    supported_dir = tmp_path / "my_standard_model"
    supported_dir.mkdir()
    (supported_dir / "model.safetensors").write_bytes(b"\x00" * 50)
    (supported_dir / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 128,
        "num_hidden_layers": 2,
    }))

    catalog = discover_local_models(search_dirs=[tmp_path])
    by_name = {m["name"]: m for m in catalog}

    assert "my_gguf_model" in by_name
    assert by_name["my_gguf_model"]["is_supported"] is False
    assert "GGUF" in by_name["my_gguf_model"]["unsupported_reason"]

    assert "my_linear_model" in by_name
    assert by_name["my_linear_model"]["is_supported"] is False
    assert "Linear Attention" in by_name["my_linear_model"]["unsupported_reason"]

    assert "my_standard_model" in by_name
    assert by_name["my_standard_model"]["is_supported"] is True
    assert by_name["my_standard_model"]["unsupported_reason"] is None


def test_packed_tensors_supports_language_model_prefix(tmp_path: Path):
    """PackedWeightRegistry should handle language_model.model.layers prefix."""
    registry = PackedWeightRegistry()
    dummy_file = tmp_path / "model.safetensors"
    dummy_file.write_bytes(b"\x00" * 100)

    tensors = [
        TensorMetadata(
            name="language_model.model.layers.0.self_attn.q_proj.weight",
            shape=(64, 64),
            dtype="F16",
            nbytes=8192,
            location=TensorLocation(file_path=dummy_file, offset=0, length=8192)
        ),
        TensorMetadata(
            name="language_model.model.layers.0.self_attn.k_proj.weight",
            shape=(64, 64),
            dtype="F16",
            nbytes=8192,
            location=TensorLocation(file_path=dummy_file, offset=8192, length=8192)
        ),
        TensorMetadata(
            name="language_model.model.layers.0.self_attn.v_proj.weight",
            shape=(64, 64),
            dtype="F16",
            nbytes=8192,
            location=TensorLocation(file_path=dummy_file, offset=16384, length=8192)
        ),
    ]

    manifest = MagicMock()
    manifest.tensors = tensors
    tensor_map = {t.name: t for t in tensors}
    manifest.get_tensor.side_effect = lambda n: tensor_map.get(n)

    registered = registry.auto_register_qkv_layers(manifest)
    assert len(registered) == 1
    assert registry.has("language_model.model.layers.0.self_attn.qkv_proj.weight")
