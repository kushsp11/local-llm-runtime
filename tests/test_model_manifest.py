import io
import json
import os
from pathlib import Path
import pytest

from llmrt.models.manifest import ModelManifest, TensorMetadata, TensorLocation
from llmrt.models.safetensors_parser import SafetensorsParser, SafetensorsParseError
from llmrt.models.adapter import LlamaArchitectureAdapter, UnsupportedArchitectureError
from llmrt.execution.planner import ExecutionPlanner
from llmrt.execution.dependency_planner import TensorDependencyPlanner
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.memory.cache import ByteLRUCache
from llmrt.memory.manager import MemoryManager
from llmrt.prefetch.engine import PrefetchEngine

from tests.fixtures import (
    create_llama_style_fixture,
    create_mistral_style_fixture,
    create_qwen2_style_fixture,
    create_multishard_llama_fixture,
    create_synthetic_safetensors_file,
)


# ==========================================
# 1. Safetensors Parser Tests
# ==========================================

def test_safetensors_parser_metadata_only(tmp_path: Path):
    """AC-02, AC-03, AC-04: Parse metadata without reading tensor payloads."""
    model_path = tmp_path / "model.safetensors"
    # Create large synthetic model: 2 layers, 1024 hidden dim -> several MBs
    create_llama_style_fixture(model_path, num_layers=2, hidden_dim=256, intermediate_dim=512)

    manifest = SafetensorsParser.parse_file(model_path)

    assert manifest.model_name == "model"
    assert manifest.architecture == "LlamaForCausalLM"
    assert manifest.tensor_count == 1 + 2 * 9 + 2  # embed + 2*9 + norm + head = 21 tensors
    assert manifest.total_bytes > 0

    # Verify tensor metadata fields
    embed_t = manifest.get_tensor("model.embed_tokens.weight")
    assert embed_t is not None
    assert embed_t.shape == (64, 256)
    assert embed_t.dtype == "F16"
    assert embed_t.nbytes == 64 * 256 * 2
    assert embed_t.location.file_path == model_path
    assert embed_t.location.offset > 8  # Past the 8-byte length prefix and json header
    assert embed_t.location.length == embed_t.nbytes


def test_safetensors_header_only_parsing_byte_ranges(tmp_path: Path, monkeypatch):
    """VH-01, VH-02: Deterministically prove that manifest parsing ONLY reads the 8-byte length prefix
    and the JSON header, and never accesses tensor payload byte ranges."""
    model_path = tmp_path / "large_model.safetensors"
    create_llama_style_fixture(model_path, num_layers=2, hidden_dim=256, intermediate_dim=512)

    file_size = model_path.stat().st_size
    read_ranges: list[tuple[int, int]] = []
    real_open = open

    class RangeTrackingFile:
        def __init__(self, f):
            self._f = f

        def read(self, size=-1):
            pos_before = self._f.tell()
            chunk = self._f.read(size)
            if chunk:
                read_ranges.append((pos_before, pos_before + len(chunk)))
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._f.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self._f, name)

    def tracking_open(path, *args, **kwargs):
        f = real_open(path, *args, **kwargs)
        if Path(path) == model_path:
            return RangeTrackingFile(f)
        return f

    monkeypatch.setattr("builtins.open", tracking_open)

    manifest = SafetensorsParser.parse_file(model_path)
    assert manifest.tensor_count > 0

    # Determine where the tensor payloads begin
    min_payload_offset = min(t.location.offset for t in manifest.tensors)
    assert min_payload_offset > 8

    # Verify that EVERY read operation stayed strictly within [0, min_payload_offset)
    total_bytes_read = sum(end - start for start, end in read_ranges)
    for start, end in read_ranges:
        assert start < min_payload_offset
        assert end <= min_payload_offset, f"Read range [{start}, {end}] encroached into tensor payload region (>={min_payload_offset})"

    # Total bytes read must equal header size + 8 bytes length prefix
    assert total_bytes_read == min_payload_offset
    assert total_bytes_read < (file_size * 0.05)


def test_safetensors_malformed_headers(tmp_path: Path):
    """VH-09: Explicit error handling for malformed metadata."""
    # 1. File too small
    tiny = tmp_path / "tiny.bin"
    tiny.write_bytes(b"123")
    with pytest.raises(SafetensorsParseError, match="too small"):
        SafetensorsParser.parse_file(tiny)

    # 2. Header length <= 0
    bad_zero = tmp_path / "bad_zero.bin"
    bad_zero.write_bytes((0).to_bytes(8, "little") + b"{}")
    with pytest.raises(SafetensorsParseError, match="Invalid header length"):
        SafetensorsParser.parse_file(bad_zero)

    # 3. Header extends beyond file size
    bad_len = tmp_path / "bad_len.bin"
    bad_len.write_bytes((999999).to_bytes(8, "little") + b"{}")
    with pytest.raises(SafetensorsParseError, match="extends beyond file size"):
        SafetensorsParser.parse_file(bad_len)

    # 4. Invalid JSON
    bad_json = tmp_path / "bad_json.bin"
    invalid_str = b"not json"
    bad_json.write_bytes(len(invalid_str).to_bytes(8, "little") + invalid_str)
    with pytest.raises(SafetensorsParseError, match="Failed to decode"):
        SafetensorsParser.parse_file(bad_json)


def test_safetensors_invalid_tensor_offsets(tmp_path: Path):
    """VH-09: Validate tensor bounds beyond file size, negative offsets, and element size mismatches."""
    # Negative / inverted offset
    bad_neg = tmp_path / "bad_neg.safetensors"
    hdr_neg = {
        "bad_tensor": {
            "dtype": "F32",
            "shape": [10],
            "data_offsets": [50, 20],  # end < start
        }
    }
    hdr_neg_bytes = json.dumps(hdr_neg).encode()
    bad_neg.write_bytes(len(hdr_neg_bytes).to_bytes(8, "little") + hdr_neg_bytes + b"\x00" * 40)
    with pytest.raises(SafetensorsParseError, match="Invalid offset range"):
        SafetensorsParser.parse_file(bad_neg)

    # Extends beyond file
    bad_offset = tmp_path / "bad_offset.safetensors"
    hdr = {
        "bad_tensor": {
            "dtype": "F32",
            "shape": [10],
            "data_offsets": [0, 999999],  # claims 999,999 bytes but file is tiny
        }
    }
    hdr_bytes = json.dumps(hdr).encode()
    bad_offset.write_bytes(len(hdr_bytes).to_bytes(8, "little") + hdr_bytes + b"\x00" * 40)
    with pytest.raises(SafetensorsParseError, match="extends beyond file size|byte size mismatch"):
        SafetensorsParser.parse_file(bad_offset)

    # Size mismatch
    bad_size = tmp_path / "bad_size.safetensors"
    hdr_size = {
        "mismatch_tensor": {
            "dtype": "F32",  # 4 bytes per item * 10 = 40 bytes
            "shape": [10],
            "data_offsets": [0, 20],  # only 20 bytes given
        }
    }
    hdr_size_bytes = json.dumps(hdr_size).encode("utf-8")
    bad_size.write_bytes(len(hdr_size_bytes).to_bytes(8, "little") + hdr_size_bytes + b"\x00" * 20)
    with pytest.raises(SafetensorsParseError, match="byte size mismatch"):
        SafetensorsParser.parse_file(bad_size)

    # Duplicate tensor name
    bad_dup = tmp_path / "bad_dup.safetensors"
    dup_raw = (
        len(b'{"t":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"t":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}')
        .to_bytes(8, "little")
        + b'{"t":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"t":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}'
        + b"\x00"
    )
    bad_dup.write_bytes(dup_raw)
    # Python json.loads keeps last key by default, so if duplicate keys exist in json string,
    # test duplicate detection when multiple shards have duplicate tensor names
    dir_dup = tmp_path / "dup_shards"
    dir_dup.mkdir()
    s1 = dir_dup / "shard1.safetensors"
    s2 = dir_dup / "shard2.safetensors"
    t_dup = {"shared_t": {"dtype": "I8", "shape": [1], "pattern": b"X"}}
    create_synthetic_safetensors_file(s1, tensors=t_dup)
    create_synthetic_safetensors_file(s2, tensors=t_dup)
    with pytest.raises(SafetensorsParseError, match="Duplicate tensor name 'shared_t'"):
        SafetensorsParser.parse_directory(dir_dup)


# ==========================================
# 2. Architecture Adapter & Execution Graph Tests
# ==========================================

def test_llama_architecture_adapter_execution_graph(tmp_path: Path):
    """VH-04, VH-05: Construct valid DAG from LLaMA model metadata."""
    model_path = tmp_path / "model.safetensors"
    create_llama_style_fixture(model_path, num_layers=2, hidden_dim=16, intermediate_dim=32)

    manifest = SafetensorsParser.parse_file(model_path)
    adapter = LlamaArchitectureAdapter()

    assert adapter.can_adapt(manifest) is True

    graph = adapter.build_execution_graph(manifest)
    assert graph.nodes
    assert len(graph.nodes) > 0
    assert len(graph.tensors) > 0

    # Validate topological order exists and graph is acyclic
    order = graph.topological_order()
    assert order[0] == "embedding"

    # Embedding -> Layer 0 input LN -> Layer 0 QKV -> Attention -> MLP -> Layer 1 ... -> Final norm -> LM head
    assert "layer_0_input_layernorm" in order
    assert "layer_0_qkv_proj" in order
    assert "layer_0_mlp_down" in order
    assert "layer_1_input_layernorm" in order
    assert "final_layernorm" in order
    assert "lm_head" in order

    # Verify order of layer 0 before layer 1
    l0_idx = order.index("layer_0_mlp_down")
    l1_idx = order.index("layer_1_input_layernorm")
    assert l0_idx < l1_idx

    # Ensure every input tensor required by the graph exists in the manifest
    manifest_tensors = {t.name for t in manifest.tensors}
    for t_name in graph.required_tensors:
        assert t_name in manifest_tensors


def test_mistral_architecture_adapter_execution_graph(tmp_path: Path):
    """VH-06: Construct valid DAG from Mistral model metadata."""
    model_path = tmp_path / "mistral_model.safetensors"
    create_mistral_style_fixture(model_path, num_layers=2, hidden_dim=16, intermediate_dim=32)

    manifest = SafetensorsParser.parse_file(model_path)
    assert manifest.architecture == "MistralForCausalLM"

    adapter = LlamaArchitectureAdapter()
    assert adapter.can_adapt(manifest) is True

    graph = adapter.build_execution_graph(manifest)
    order = graph.topological_order()
    assert order[0] == "embedding"
    assert "layer_0_qkv_proj" in order
    assert "layer_1_mlp_down" in order
    assert "final_layernorm" in order
    assert "lm_head" in order

    # Test candidate generation on Mistral graph
    plan = ExecutionPlanner.create_plan(graph)
    tensor_sizes = {t.name: t.nbytes for t in manifest.tensors}
    dep_planner = TensorDependencyPlanner(plan, max_lookahead_steps=3, tensor_sizes=tensor_sizes)
    cands = dep_planner.get_prefetch_candidates(current_step="embedding", lookahead=2)
    assert "model.layers.0.input_layernorm.weight" in cands


def test_qwen2_architecture_adapter_execution_graph(tmp_path: Path):
    """VH-07: Construct valid DAG from Qwen2 model metadata."""
    model_path = tmp_path / "qwen2_model.safetensors"
    create_qwen2_style_fixture(model_path, num_layers=2, hidden_dim=16, intermediate_dim=32)

    manifest = SafetensorsParser.parse_file(model_path)
    assert manifest.architecture == "Qwen2ForCausalLM"

    adapter = LlamaArchitectureAdapter()
    assert adapter.can_adapt(manifest) is True

    graph = adapter.build_execution_graph(manifest)
    order = graph.topological_order()
    assert order[0] == "embedding"
    assert "layer_0_qkv_proj" in order
    assert "final_layernorm" in order


def test_unsupported_architecture_error(tmp_path: Path):
    """VH-04: Explicit detection of unsupported architectures."""
    unsupported_path = tmp_path / "custom.safetensors"
    tensors = {
        "custom_matrix": {"dtype": "F32", "shape": [4, 4], "pattern": b"1234"},
    }
    create_synthetic_safetensors_file(
        unsupported_path, tensors=tensors, metadata={"architecture": "CustomUnknownModel"}
    )
    manifest = SafetensorsParser.parse_file(unsupported_path)
    adapter = LlamaArchitectureAdapter()

    assert adapter.can_adapt(manifest) is False
    with pytest.raises(UnsupportedArchitectureError, match="not supported"):
        adapter.build_execution_graph(manifest)


# ==========================================
# 3. Real Storage Lookup & Selective Read Tests
# ==========================================

def test_real_tensor_storage_lookup_without_full_read(tmp_path: Path, monkeypatch):
    """VH-03: Retrieve specific tensor by physical location and prove NO unrelated payloads are read."""
    model_path = tmp_path / "model.safetensors"
    create_llama_style_fixture(model_path, num_layers=2, hidden_dim=16, intermediate_dim=32)

    manifest = SafetensorsParser.parse_file(model_path)
    target_tensor = manifest.get_tensor("model.layers.1.self_attn.q_proj.weight")
    assert target_tensor is not None

    pread_calls: list[tuple[int, int]] = []  # (offset, nbytes)
    real_pread = os.pread

    def tracking_pread(fd, nbytes, offset):
        pread_calls.append((offset, nbytes))
        return real_pread(fd, nbytes, offset)

    monkeypatch.setattr(os, "pread", tracking_pread)

    with AsyncTensorStore(model_path, manifest=manifest) as store:
        data = store.read_sync(target_tensor)
        assert len(data) == target_tensor.nbytes
        assert data.startswith(b"Q_1")  # Matches pattern written in fixture

        # Prove exact range read
        assert len(pread_calls) == 1
        read_offset, read_nbytes = pread_calls[0]
        assert read_offset == target_tensor.location.offset
        assert read_nbytes == target_tensor.location.length

        # Read by string ID
        pread_calls.clear()
        data_by_str = store.read_sync("model.layers.1.self_attn.q_proj.weight")
        assert data_by_str == data
        assert len(pread_calls) == 1
        assert pread_calls[0] == (target_tensor.location.offset, target_tensor.location.length)


def test_multishard_manifest_and_storage_retrieval(tmp_path: Path):
    """VH-08: Validate multi-shard Safetensors parsing, cross-shard graph, and per-shard reads."""
    model_dir = tmp_path / "multishard_llama"
    create_multishard_llama_fixture(model_dir, num_layers=2, hidden_dim=16, intermediate_dim=32)

    # 1. Parse directory with index.json
    manifest = SafetensorsParser.parse_directory(model_dir)
    assert len(manifest.source_files) == 2
    assert manifest.tensor_count == 21
    assert manifest.architecture == "LlamaForCausalLM"

    # Verify tensor locations point to distinct shard files
    t_layer0 = manifest.get_tensor("model.layers.0.self_attn.q_proj.weight")
    t_layer1 = manifest.get_tensor("model.layers.1.self_attn.q_proj.weight")
    assert t_layer0 is not None and t_layer1 is not None
    assert t_layer0.location.file_path.name == "model-00001-of-00002.safetensors"
    assert t_layer1.location.file_path.name == "model-00002-of-00002.safetensors"

    # 2. Build execution graph across shards
    adapter = LlamaArchitectureAdapter()
    graph = adapter.build_execution_graph(manifest)
    assert len(graph.nodes) > 0
    order = graph.topological_order()
    assert order[0] == "embedding"
    assert "layer_0_qkv_proj" in order
    assert "layer_1_qkv_proj" in order

    # 3. Read tensors from different shards using AsyncTensorStore
    with AsyncTensorStore(model_dir, manifest=manifest) as store:
        data0 = store.read_sync(t_layer0)
        assert len(data0) == t_layer0.nbytes
        assert data0.startswith(b"Q_0_S1")

        data1 = store.read_sync(t_layer1)
        assert len(data1) == t_layer1.nbytes
        assert data1.startswith(b"Q_1_S2")


# ==========================================
# 4. M2 Prefetch Integration with Real Model Graph
# ==========================================

def test_real_model_graph_prefetch_integration(tmp_path: Path):
    """AC-10, AC-11: Integrate real model graph with existing M2 DependencyPlanner and PrefetchEngine."""
    model_path = tmp_path / "model.safetensors"
    create_llama_style_fixture(model_path, num_layers=2, hidden_dim=16, intermediate_dim=32)

    manifest = SafetensorsParser.parse_file(model_path)
    adapter = LlamaArchitectureAdapter()
    graph = adapter.build_execution_graph(manifest)
    plan = ExecutionPlanner.create_plan(graph)

    tensor_sizes = {t.name: t.nbytes for t in manifest.tensors}
    dep_planner = TensorDependencyPlanner(plan, max_lookahead_steps=4, tensor_sizes=tensor_sizes)

    # When executing "embedding", what are upcoming candidates?
    # Next nodes: layer_0_input_layernorm, layer_0_qkv_proj, layer_0_attention_core, layer_0_attn_output
    candidates = dep_planner.get_prefetch_candidates(current_step="embedding", lookahead=3)
    assert len(candidates) > 0
    # Must include layer 0 weights
    assert "model.layers.0.input_layernorm.weight" in candidates
    assert "model.layers.0.self_attn.q_proj.weight" in candidates

    # Now verify runtime prefetching with MemoryManager
    with AsyncTensorStore(model_path, manifest=manifest, max_workers=2) as store:
        cache = ByteLRUCache(128 * 1024)
        engine = PrefetchEngine(store=store, cache=cache, max_workers=2)
        engine.dependency_planner = dep_planner
        memory = MemoryManager(store=store, ram_budget_bytes=128 * 1024, prefetch_engine=engine, manifest=manifest)
        engine.cache = memory.ram

        # 1. Execute embedding
        data_emb = memory.get("model.embed_tokens.weight")
        assert len(data_emb) == manifest.get_tensor("model.embed_tokens.weight").nbytes

        # 2. Prefetch for embedding node
        submitted = memory.prefetch_for_node("embedding", lookahead=3)
        assert submitted > 0

        engine.wait_all(timeout=2.0)

        # 3. Access layer 0 input norm and Q proj from memory -> should be prefetch hits!
        ln_data = memory.get("model.layers.0.input_layernorm.weight")
        q_data = memory.get("model.layers.0.self_attn.q_proj.weight")

        assert len(ln_data) > 0
        assert len(q_data) > 0
        assert memory.stats["prefetch_hits"] >= 2

        engine.shutdown()
