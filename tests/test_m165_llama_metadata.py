"""M16.5 — Tests for Llama 3.2 3B Metadata Extraction and Validation."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

METADATA_PATH = Path("benchmarks/data/m165_model_metadata.json")


def test_m165_model_metadata_structure():
    """Verify discovered metadata fields against milestone requirements."""
    assert METADATA_PATH.exists(), f"Metadata file {METADATA_PATH} missing"
    with open(METADATA_PATH) as f:
        meta = json.load(f)

    required_fields = [
        "architecture",
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "max_position_embeddings",
        "rope_theta",
        "rope_scaling",
        "tie_word_embeddings",
        "hidden_act",
        "dtype",
        "total_model_bytes",
        "number_of_shards",
        "number_of_tensors",
        "largest_tensor",
        "largest_layer_working_set_bytes",
        "weight_bytes_per_layer",
    ]
    for field in required_fields:
        assert field in meta, f"Missing required field {field} in metadata"

    assert meta["architecture"] == "LlamaForCausalLM"
    assert meta["num_hidden_layers"] == 28
    assert meta["hidden_size"] == 3072
    assert meta["intermediate_size"] == 8192
    assert meta["num_attention_heads"] == 24
    assert meta["num_key_value_heads"] == 8
    assert meta["head_dim"] == 128
    assert meta["vocab_size"] == 128256
    assert meta["rope_theta"] == 500000.0
    assert meta["rope_scaling"]["rope_type"] == "llama3"
    assert meta["number_of_shards"] == 2
    assert meta["number_of_tensors"] == 254
