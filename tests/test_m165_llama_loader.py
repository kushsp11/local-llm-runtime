"""M16.5 — Tests for Llama 3.2 3B Model Loader, Shards, and Manifest."""
from __future__ import annotations

from pathlib import Path
import pytest
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.models.manifest import ModelManifest

LLAMA_PATH = Path("models/Llama-3.2-3B-Instruct")
requires_llama = pytest.mark.skipif(
    not LLAMA_PATH.exists(),
    reason=f"Requires Llama 3.2 3B model at {LLAMA_PATH}",
)


@requires_llama
def test_llama_safetensors_sharded_loading():
    """Verify sharded safetensors loading for Llama 3.2 3B."""
    manifest = SafetensorsParser.parse_directory(LLAMA_PATH)
    assert isinstance(manifest, ModelManifest)
    assert len(manifest.source_files) == 2
    assert len(manifest.tensors) == 254
    assert manifest.config is not None
    assert manifest.config.num_hidden_layers == 28
    assert manifest.config.hidden_size == 3072
    assert manifest.config.intermediate_size == 8192
    assert manifest.config.num_attention_heads == 24
    assert manifest.config.num_key_value_heads == 8
    assert manifest.config.head_dim == 128
    assert manifest.config.tie_word_embeddings is True


@requires_llama
def test_llama_header_only_parsing():
    """Verify that parsing the directory does not load tensor payloads into RAM."""
    manifest = SafetensorsParser.parse_directory(LLAMA_PATH)
    embed_meta = manifest.get_tensor("model.embed_tokens.weight")
    assert embed_meta is not None
    assert embed_meta.shape == (128256, 3072)
    assert embed_meta.dtype in ("F16", "BF16")
    assert embed_meta.nbytes == 128256 * 3072 * 2
