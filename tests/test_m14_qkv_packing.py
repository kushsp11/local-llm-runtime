"""M14 Tests: QKV Weight Packing and Metadata Abstraction."""
import hashlib
import json
import pytest
from pathlib import Path

from llmrt.models.manifest import TensorLocation, TensorMetadata
from llmrt.models.packed_tensors import PackedSlice, PackedTensorMetadata, PackedWeightRegistry


def test_packed_metadata_creation_and_fingerprint():
    q_meta = TensorMetadata("model.layers.0.self_attn.q_proj.weight", (576, 576), "BF16", 663552, TensorLocation(Path("model.safetensors"), 1000, 663552))
    k_meta = TensorMetadata("model.layers.0.self_attn.k_proj.weight", (192, 576), "BF16", 221184, TensorLocation(Path("model.safetensors"), 664552, 221184))
    v_meta = TensorMetadata("model.layers.0.self_attn.v_proj.weight", (192, 576), "BF16", 221184, TensorLocation(Path("model.safetensors"), 885736, 221184))

    packed_meta = PackedTensorMetadata.create_qkv_metadata(
        "model.layers.0.self_attn.qkv_proj.weight",
        q_meta, k_meta, v_meta,
    )

    assert packed_meta.name == "model.layers.0.self_attn.qkv_proj.weight"
    assert packed_meta.shape == (960, 576)
    assert packed_meta.dtype == "BF16"
    assert packed_meta.nbytes == 663552 + 221184 + 221184
    assert len(packed_meta.slices) == 3
    assert packed_meta.slices[0].dest_start_row == 0
    assert packed_meta.slices[0].dest_end_row == 576
    assert packed_meta.slices[1].dest_start_row == 576
    assert packed_meta.slices[1].dest_end_row == 768
    assert packed_meta.slices[2].dest_start_row == 768
    assert packed_meta.slices[2].dest_end_row == 960

    # Fingerprint must be reproducible and deterministic
    assert len(packed_meta.fingerprint) == 64
    d = packed_meta.to_dict()
    assert d["name"] == packed_meta.name
    assert d["fingerprint"] == packed_meta.fingerprint


def test_packed_metadata_validation_errors():
    q_meta = TensorMetadata("q", (576, 576), "BF16", 663552, TensorLocation(Path("a"), 0, 663552))
    k_meta_mismatch_dtype = TensorMetadata("k", (192, 576), "F32", 442368, TensorLocation(Path("b"), 0, 442368))
    v_meta = TensorMetadata("v", (192, 576), "BF16", 221184, TensorLocation(Path("c"), 0, 221184))

    with pytest.raises(ValueError, match="mismatched dtypes"):
        PackedTensorMetadata.create_qkv_metadata("packed", q_meta, k_meta_mismatch_dtype, v_meta)

    k_meta_mismatch_dim = TensorMetadata("k", (192, 512), "BF16", 196608, TensorLocation(Path("b"), 0, 196608))
    with pytest.raises(ValueError, match="Mismatched input dimensions"):
        PackedTensorMetadata.create_qkv_metadata("packed", q_meta, k_meta_mismatch_dim, v_meta)


def test_packed_weight_registry_synthesis():
    registry = PackedWeightRegistry()
    q_bytes = b"Q" * 100
    k_bytes = b"K" * 50
    v_bytes = b"V" * 50

    q_meta = TensorMetadata("q", (10, 5), "BF16", 100, TensorLocation(Path("a"), 0, 100))
    k_meta = TensorMetadata("k", (5, 5), "BF16", 50, TensorLocation(Path("b"), 0, 50))
    v_meta = TensorMetadata("v", (5, 5), "BF16", 50, TensorLocation(Path("c"), 0, 50))

    packed_meta = PackedTensorMetadata.create_qkv_metadata("qkv", q_meta, k_meta, v_meta)
    registry.register(packed_meta)

    store = {"q": q_bytes, "k": k_bytes, "v": v_bytes}
    synth = registry.synthesize_bytes("qkv", lambda name: store[name])

    assert synth == q_bytes + k_bytes + v_bytes
    assert len(synth) == 200

    # Invalidation / clear
    assert registry.has("qkv")
    registry.clear()
    assert not registry.has("qkv")
