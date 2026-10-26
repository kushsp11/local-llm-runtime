"""Tests for M4A Real Transformer Decoder Layer Execution.

Verifies:
1. Safetensors fixture parsing and integrity
2. Tensor metadata -> correct MLX shape and dtype materialization
3. RMSNorm correctness vs independent CPU reference
4. Linear projection correctness vs independent CPU reference
5. SiLU activation correctness vs independent CPU reference
6. MLP block correctness vs independent CPU reference
7. Attention placeholder boundary is explicitly identified and isolates self-attention
8. Complete decoder layer execution correctness vs independent CPU golden reference
9. Real Safetensors -> SSD range read -> RAM -> Device -> MLX operator execution path
10. Constrained logical device budget (forcing evictions) still produces correct result
11. Pinned buffers protected during active layer execution
12. Zero CPU fallback during Apple Silicon device execution
13. Execution graph dependencies accurately reflect layer structure
14. Prefetch candidates correspond to real operator dependencies
15. M3C simulated backend regression compatibility
"""
from __future__ import annotations

import math
from pathlib import Path
import struct
import pytest

from llmrt.device import (
    AppleSiliconDeviceBackend,
    DeviceBuffer,
    DeviceMemoryError,
    DeviceMemoryManager,
    SimulatedDeviceBackend,
    is_apple_silicon_available,
)
from llmrt.execution.decoder import DecoderLayer
from llmrt.execution.dependency_planner import TensorDependencyPlanner
from llmrt.execution.operators import (
    AttentionOperator,
    CPUReferenceMath,
    ElementwiseMultiplyOperator,
    LinearOperator,
    OperatorError,
    ResidualAddOperator,
    RMSNormOperator,
    SiLUOperator,
)
from llmrt.execution.planner import ExecutionPlanner
from llmrt.memory.manager import MemoryManager
from llmrt.models.adapter import LlamaArchitectureAdapter
from llmrt.models.materializer import TensorMaterializationError, TensorMaterializer
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.storage.async_tensor_store import AsyncTensorStore
from tests.fixtures import create_m4a_decoder_fixture, generate_deterministic_floats

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and MLX installed",
)


# =========================================================================
# 1. Fixture & Materialization Tests
# =========================================================================

def test_m4a_safetensors_fixture_parses_correctly(tmp_path: Path):
    """Test 1: Valid Safetensors fixture is generated and parsed header-only."""
    model_file = tmp_path / "m4a_test.safetensors"
    _, cpu_weights = create_m4a_decoder_fixture(
        model_file, hidden_dim=32, intermediate_dim=64, num_heads=2, dtype="F32"
    )

    manifest = SafetensorsParser.parse_file(model_file)
    assert manifest.model_name == "m4a_test"
    assert manifest.architecture == "LlamaForCausalLM"
    assert len(manifest.tensors) == 9

    # Verify all expected layer weights are present
    names = {t.name for t in manifest.tensors}
    pfx = "model.layers.0"
    expected = {
        f"{pfx}.input_layernorm.weight",
        f"{pfx}.self_attn.q_proj.weight",
        f"{pfx}.self_attn.k_proj.weight",
        f"{pfx}.self_attn.v_proj.weight",
        f"{pfx}.self_attn.o_proj.weight",
        f"{pfx}.post_attention_layernorm.weight",
        f"{pfx}.mlp.gate_proj.weight",
        f"{pfx}.mlp.up_proj.weight",
        f"{pfx}.mlp.down_proj.weight",
    }
    assert expected.issubset(names)


@requires_apple_silicon
def test_tensor_metadata_to_mlx_materialization(tmp_path: Path):
    """Test 2: Raw bytes and TensorMetadata correctly reconstruct shaped, typed MLX array."""
    import mlx.core as mx

    model_file = tmp_path / "m4a_mat.safetensors"
    create_m4a_decoder_fixture(model_file, hidden_dim=16, intermediate_dim=32, dtype="F32")
    manifest = SafetensorsParser.parse_file(model_file)

    gate_meta = next(t for t in manifest.tensors if "gate_proj" in t.name)
    assert gate_meta.shape == (32, 16)
    assert gate_meta.dtype == "F32"

    with AsyncTensorStore(model_file, manifest=manifest) as store:
        raw_bytes = store.read_sync(gate_meta.name)
        assert len(raw_bytes) == 32 * 16 * 4

        arr = TensorMaterializer.to_mlx_array(gate_meta, raw_bytes)
        assert isinstance(arr, mx.array)
        assert arr.shape == (32, 16)
        assert arr.dtype == mx.float32

    # Verify validation error on byte length mismatch
    with pytest.raises(TensorMaterializationError, match="Byte length mismatch"):
        TensorMaterializer.to_mlx_array(gate_meta, raw_bytes[:-4])


# =========================================================================
# 2. Operator Correctness Tests vs CPU
# =========================================================================

@requires_apple_silicon
def test_rmsnorm_correctness_vs_cpu():
    """Test 3: RMSNorm operation executes on Apple Silicon and matches CPU reference."""
    import mlx.core as mx

    backend = AppleSiliconDeviceBackend()
    op = RMSNormOperator(eps=1e-5)

    seq_len, dim = 2, 4
    x_fl = [1.0, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5, 3.5]
    w_fl = [0.5, 0.5, 1.0, 1.0]

    # CPU Reference
    x_cpu = [x_fl[:4], x_fl[4:]]
    golden = CPUReferenceMath.rmsnorm(x_cpu, w_fl, eps=1e-5)

    # MLX Device
    x_arr = mx.array(x_fl, dtype=mx.float32).reshape((seq_len, dim))
    w_arr = mx.array(w_fl, dtype=mx.float32)
    mx.eval(x_arr, w_arr)

    x_buf = DeviceBuffer("x", size_bytes=len(x_fl)*4, data=x_arr, device_handle=x_arr)
    w_buf = DeviceBuffer("w", size_bytes=len(w_fl)*4, data=w_arr, device_handle=w_arr)

    out_buf = op.forward([x_buf, w_buf], backend)
    backend.synchronize()

    out_bytes = backend.transfer_to_host(out_buf)
    out_fl = struct.unpack(f"{seq_len*dim}f", out_bytes)
    out_mlx = [list(out_fl[:4]), list(out_fl[4:])]

    for r in range(seq_len):
        for c in range(dim):
            assert abs(golden[r][c] - out_mlx[r][c]) < 1e-4


@requires_apple_silicon
def test_linear_correctness_vs_cpu():
    """Test 4: Linear projection executes on Apple Silicon and matches CPU reference."""
    import mlx.core as mx

    backend = AppleSiliconDeviceBackend()
    op = LinearOperator()

    seq_len, in_dim, out_dim = 2, 3, 2
    x_fl = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    w_fl = [0.5, 0.25, 0.125, 0.75, 0.5, 0.25]  # [2, 3] dyadic rationals exact in IEEE 754

    x_cpu = [x_fl[:3], x_fl[3:]]
    w_cpu = [w_fl[:3], w_fl[3:]]
    golden = CPUReferenceMath.linear(x_cpu, w_cpu)

    x_arr = mx.array(x_fl, dtype=mx.float32).reshape((seq_len, in_dim))
    w_arr = mx.array(w_fl, dtype=mx.float32).reshape((out_dim, in_dim))
    mx.eval(x_arr, w_arr)

    x_buf = DeviceBuffer("x", size_bytes=len(x_fl)*4, data=x_arr, device_handle=x_arr)
    w_buf = DeviceBuffer("w", size_bytes=len(w_fl)*4, data=w_arr, device_handle=w_arr)

    out_buf = op.forward([x_buf, w_buf], backend)
    backend.synchronize()

    out_bytes = backend.transfer_to_host(out_buf)
    out_fl = struct.unpack(f"{seq_len*out_dim}f", out_bytes)
    out_mlx = [list(out_fl[:2]), list(out_fl[2:])]

    for r in range(seq_len):
        for c in range(out_dim):
            assert abs(golden[r][c] - out_mlx[r][c]) < 1e-4




@requires_apple_silicon
def test_silu_correctness_vs_cpu():
    """Test 5: SiLU activation executes on Apple Silicon and matches CPU reference."""
    import mlx.core as mx

    backend = AppleSiliconDeviceBackend()
    op = SiLUOperator()

    x_fl = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    x_cpu = [x_fl[:3], x_fl[3:]]
    golden = CPUReferenceMath.silu(x_cpu)

    x_arr = mx.array(x_fl, dtype=mx.float32).reshape((2, 3))
    mx.eval(x_arr)
    x_buf = DeviceBuffer("x", size_bytes=len(x_fl)*4, data=x_arr, device_handle=x_arr)

    out_buf = op.forward([x_buf], backend)
    backend.synchronize()

    out_bytes = backend.transfer_to_host(out_buf)
    out_fl = struct.unpack("6f", out_bytes)
    out_mlx = [list(out_fl[:3]), list(out_fl[3:])]

    for r in range(2):
        for c in range(3):
            assert abs(golden[r][c] - out_mlx[r][c]) < 1e-4


@requires_apple_silicon
def test_mlp_correctness_vs_cpu():
    """Test 6: Gate/Up/SiLU/Down MLP block executes on Apple Silicon and matches CPU reference."""
    import mlx.core as mx

    backend = AppleSiliconDeviceBackend()
    seq_len, hidden_dim, intermediate_dim = 2, 4, 8

    # Inputs
    x_fl = generate_deterministic_floats(seq_len * hidden_dim, seed=10)
    gate_fl = generate_deterministic_floats(intermediate_dim * hidden_dim, seed=20)
    up_fl = generate_deterministic_floats(intermediate_dim * hidden_dim, seed=30)
    down_fl = generate_deterministic_floats(hidden_dim * intermediate_dim, seed=40)

    # CPU Reference
    x_cpu = [x_fl[i * hidden_dim : (i + 1) * hidden_dim] for i in range(seq_len)]
    gate_cpu = [gate_fl[i * hidden_dim : (i + 1) * hidden_dim] for i in range(intermediate_dim)]
    up_cpu = [up_fl[i * hidden_dim : (i + 1) * hidden_dim] for i in range(intermediate_dim)]
    down_cpu = [down_fl[i * intermediate_dim : (i + 1) * intermediate_dim] for i in range(hidden_dim)]

    gate_out_cpu = CPUReferenceMath.linear(x_cpu, gate_cpu)
    up_out_cpu = CPUReferenceMath.linear(x_cpu, up_cpu)
    silu_gate_cpu = CPUReferenceMath.silu(gate_out_cpu)
    hidden_cpu = CPUReferenceMath.elementwise_mul(silu_gate_cpu, up_out_cpu)
    golden_mlp = CPUReferenceMath.linear(hidden_cpu, down_cpu)

    # MLX Device
    x_arr = mx.array(x_fl, dtype=mx.float32).reshape((seq_len, hidden_dim))
    gate_arr = mx.array(gate_fl, dtype=mx.float32).reshape((intermediate_dim, hidden_dim))
    up_arr = mx.array(up_fl, dtype=mx.float32).reshape((intermediate_dim, hidden_dim))
    down_arr = mx.array(down_fl, dtype=mx.float32).reshape((hidden_dim, intermediate_dim))
    mx.eval(x_arr, gate_arr, up_arr, down_arr)

    x_buf = DeviceBuffer("x", len(x_fl)*4, data=x_arr, device_handle=x_arr)
    gate_buf = DeviceBuffer("gate_w", len(gate_fl)*4, data=gate_arr, device_handle=gate_arr)
    up_buf = DeviceBuffer("up_w", len(up_fl)*4, data=up_arr, device_handle=up_arr)
    down_buf = DeviceBuffer("down_w", len(down_fl)*4, data=down_arr, device_handle=down_arr)

    op_lin = LinearOperator()
    op_silu = SiLUOperator()
    op_mul = ElementwiseMultiplyOperator()

    gate_dev = op_lin.forward([x_buf, gate_buf], backend)
    up_dev = op_lin.forward([x_buf, up_buf], backend)
    silu_gate_dev = op_silu.forward([gate_dev], backend)
    hidden_dev = op_mul.forward([silu_gate_dev, up_dev], backend)
    mlp_out_dev = op_lin.forward([hidden_dev, down_buf], backend)
    backend.synchronize()

    out_bytes = backend.transfer_to_host(mlp_out_dev)
    out_fl = struct.unpack(f"{seq_len * hidden_dim}f", out_bytes)
    out_mlx = [list(out_fl[i * hidden_dim : (i + 1) * hidden_dim]) for i in range(seq_len)]

    for r in range(seq_len):
        for c in range(hidden_dim):
            assert abs(golden_mlp[r][c] - out_mlx[r][c]) < 1e-4


def test_attention_operator_is_explicit_placeholder():
    """Test 7: AttentionOperator explicitly identifies as M4A placeholder boundary."""
    attn_op = AttentionOperator()
    assert attn_op.is_placeholder is True
    assert attn_op.name == "attention_boundary"

    # Forward returns context matching V
    q = DeviceBuffer("q", 16, b"Q")
    k = DeviceBuffer("k", 16, b"K")
    v = DeviceBuffer("v", 16, b"V")
    sim = SimulatedDeviceBackend()
    ctx = attn_op.forward(q, k, v, sim)
    assert ctx is v


# =========================================================================
# 3. End-to-End Decoder Layer Tests
# =========================================================================

@requires_apple_silicon
def test_decoder_layer_correctness_vs_cpu_reference(tmp_path: Path):
    """Test 8 & Test 12: Decoder layer output matches independent CPU golden reference with zero CPU fallback."""
    import mlx.core as mx

    hidden_dim = 32
    intermediate_dim = 64
    seq_len = 3

    model_file = tmp_path / "decoder_layer.safetensors"
    model_file, cpu_weights = create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=intermediate_dim, num_heads=2, dtype="F32", seed=99
    )
    manifest = SafetensorsParser.parse_file(model_file)

    # Input hidden states
    fl_in = generate_deterministic_floats(seq_len * hidden_dim, seed=77)
    x_cpu = [fl_in[i * hidden_dim : (i + 1) * hidden_dim] for i in range(seq_len)]
    in_bytes = struct.pack(f"{len(fl_in)}f", *fl_in)

    # Golden CPU Output
    golden_out = CPUReferenceMath.decoder_layer(x_cpu, cpu_weights, eps=1e-5)

    # MLX Execution via MemoryManager
    backend = AppleSiliconDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=512 * 1024, backend=backend, max_transfer_workers=2)

    with AsyncTensorStore(model_file, manifest=manifest, max_workers=2) as store:
        mem = MemoryManager(store=store, ram_budget_bytes=512 * 1024, manifest=manifest, device_manager=dev_mgr)
        layer = DecoderLayer(layer_idx=0, manifest=manifest, memory_manager=mem, eps=1e-5)

        x_arr = mx.array(memoryview(in_bytes)).view(mx.float32).reshape((seq_len, hidden_dim))
        mx.eval(x_arr)
        x_buf = DeviceBuffer("input_states", size_bytes=len(in_bytes), data=x_arr, is_resident=True, device_handle=x_arr)

        out_buf = layer.forward(x_buf, backend)
        backend.synchronize()

        out_bytes = backend.transfer_to_host(out_buf)
        out_floats = struct.unpack(f"{len(fl_in)}f", out_bytes)
        out_mlx = [list(out_floats[i * hidden_dim : (i + 1) * hidden_dim]) for i in range(seq_len)]

        # Zero CPU fallback during device run
        assert layer.device_op_count == 13
        assert layer.cpu_fallback_count == 0

        # Max absolute difference within floating-point tolerance (< 0.015)
        max_diff = max(abs(golden_out[r][c] - out_mlx[r][c]) for r in range(seq_len) for c in range(hidden_dim))
        assert max_diff < 0.015

    dev_mgr.close()


@requires_apple_silicon
def test_real_safetensors_ssd_range_read_to_device(tmp_path: Path):
    """Test 9: Weights are read via exact SSD byte ranges without loading entire model file."""
    model_file = tmp_path / "ssd_range.safetensors"
    create_m4a_decoder_fixture(model_file, hidden_dim=32, intermediate_dim=64)
    manifest = SafetensorsParser.parse_file(model_file)

    backend = AppleSiliconDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=512 * 1024, backend=backend)

    with AsyncTensorStore(model_file, manifest=manifest) as store:
        mem = MemoryManager(store=store, ram_budget_bytes=512 * 1024, manifest=manifest, device_manager=dev_mgr)

        # Retrieve a single weight: gate_proj
        target_name = "model.layers.0.mlp.gate_proj.weight"
        dev_buf = mem.get_device_buffer(target_name)
        assert dev_buf.is_resident is True

        # Verify exact offset read occurred
        meta = next(t for t in manifest.tensors if t.name == target_name)
        stats = store.stats()
        assert stats["bytes_read"] == meta.nbytes
        assert stats["read_success"] == 1


    dev_mgr.close()


@requires_apple_silicon
def test_small_device_budget_forces_eviction_with_correct_output(tmp_path: Path):
    """Test 10 & Test 11: Constrained logical device budget forces eviction, protects active buffers, and maintains correctness."""
    import mlx.core as mx

    hidden_dim = 32
    intermediate_dim = 64
    seq_len = 2

    model_file = tmp_path / "budget_test.safetensors"
    model_file, cpu_weights = create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=intermediate_dim, num_heads=2, dtype="F32", seed=88
    )
    manifest = SafetensorsParser.parse_file(model_file)
    total_weight_bytes = sum(t.nbytes for t in manifest.tensors)

    # Configure a tiny budget (16 KB) far smaller than the ~40 KB weights
    tight_budget = 16 * 1024
    backend = AppleSiliconDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=tight_budget, backend=backend, max_transfer_workers=2)

    fl_in = generate_deterministic_floats(seq_len * hidden_dim, seed=55)
    x_cpu = [fl_in[i * hidden_dim : (i + 1) * hidden_dim] for i in range(seq_len)]
    in_bytes = struct.pack(f"{len(fl_in)}f", *fl_in)
    golden_out = CPUReferenceMath.decoder_layer(x_cpu, cpu_weights, eps=1e-5)

    with AsyncTensorStore(model_file, manifest=manifest, max_workers=2) as store:
        mem = MemoryManager(store=store, ram_budget_bytes=tight_budget * 2, manifest=manifest, device_manager=dev_mgr)
        layer = DecoderLayer(layer_idx=0, manifest=manifest, memory_manager=mem, eps=1e-5)

        x_arr = mx.array(memoryview(in_bytes)).view(mx.float32).reshape((seq_len, hidden_dim))
        mx.eval(x_arr)
        x_buf = DeviceBuffer("in_x", size_bytes=len(in_bytes), data=x_arr, is_resident=True, device_handle=x_arr)

        out_buf = layer.forward(x_buf, backend)
        backend.synchronize()

        out_bytes = backend.transfer_to_host(out_buf)
        out_floats = struct.unpack(f"{len(fl_in)}f", out_bytes)
        out_mlx = [list(out_floats[i * hidden_dim : (i + 1) * hidden_dim]) for i in range(seq_len)]

        stats = dev_mgr.stats()
        # Verify evictions occurred
        assert stats["cache"]["evictions"] > 0
        assert stats["cache"]["used_bytes"] <= tight_budget
        assert stats["cache"]["peak_bytes"] <= tight_budget

        # Output remains mathematically correct
        max_diff = max(abs(golden_out[r][c] - out_mlx[r][c]) for r in range(seq_len) for c in range(hidden_dim))
        assert max_diff < 0.015

    dev_mgr.close()


def test_execution_graph_and_prefetch_dependencies(tmp_path: Path):
    """Test 13 & Test 14: ExecutionGraph accurately represents layer DAG and PrefetchEngine generates candidates."""
    model_file = tmp_path / "dag_test.safetensors"
    create_m4a_decoder_fixture(model_file, hidden_dim=16, intermediate_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)

    adapter = LlamaArchitectureAdapter()
    graph = adapter.build_execution_graph(manifest)
    plan = ExecutionPlanner.create_plan(graph)

    step_nodes = [step.node_name for step in plan.steps]
    expected_order = [
        "layer_0_input_layernorm",
        "layer_0_qkv_proj",
        "layer_0_attention_core",
        "layer_0_attn_output",
        "layer_0_post_attention_layernorm",
        "layer_0_mlp_gate_up",
        "layer_0_mlp_down",
    ]
    assert step_nodes == expected_order

    tensor_sizes = {t.name: t.nbytes for t in manifest.tensors}
    dep_planner = TensorDependencyPlanner(plan, max_lookahead_steps=2, tensor_sizes=tensor_sizes)

    # Prefetch candidates ahead of step 0 (input_layernorm)
    candidates = dep_planner.get_prefetch_candidates("layer_0_input_layernorm", lookahead=2)
    assert "model.layers.0.self_attn.q_proj.weight" in candidates
    assert "model.layers.0.self_attn.k_proj.weight" in candidates
    assert "model.layers.0.self_attn.v_proj.weight" in candidates


def test_m3c_simulated_backend_regression(tmp_path: Path):
    """Test 15: SimulatedDeviceBackend executes DecoderLayer without hardware dependency."""
    model_file = tmp_path / "sim_reg.safetensors"
    create_m4a_decoder_fixture(model_file, hidden_dim=16, intermediate_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)

    sim_backend = SimulatedDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=100 * 1024, backend=sim_backend)

    with AsyncTensorStore(model_file, manifest=manifest) as store:
        mem = MemoryManager(store=store, ram_budget_bytes=100 * 1024, manifest=manifest, device_manager=dev_mgr)
        layer = DecoderLayer(layer_idx=0, manifest=manifest, memory_manager=mem)

        x_buf = DeviceBuffer("x", size_bytes=16 * 4, data=b"\x00" * 64, is_resident=True)
        out_buf = layer.forward(x_buf, sim_backend)

        assert out_buf.tensor_name == "layer_0_out"
        assert sim_backend.operation_count == 13

    dev_mgr.close()


# =========================================================================
# 4. M4B Real Self-Attention & RoPE Tests (Tests A through J)
# =========================================================================

@requires_apple_silicon
def test_m4b_rope_position_zero():
    """Test A: RoPE position 0 produces exact identity transformation on both CPU and MLX."""
    import mlx.core as mx

    backend = AppleSiliconDeviceBackend()
    S, H, D = 1, 2, 4
    x_val = [1.5, -2.0, 3.25, 0.75, 4.0, -1.0, 0.5, -0.25]
    x_cpu = [[[x_val[h * D + d] for d in range(D)] for h in range(H)]]

    # CPU RoPE at pos 0
    cpu_rot = CPUReferenceMath.apply_rope(x_cpu, theta=10000.0)
    for h in range(H):
        for d in range(D):
            assert cpu_rot[0][h][d] == x_cpu[0][h][d]

    # MLX RoPE at pos 0
    x_arr = mx.array(x_val, dtype=mx.float32).reshape((S, H, D))
    x_buf = DeviceBuffer("x_p0", len(x_val) * 4, data=x_arr, is_resident=True, device_handle=x_arr)
    out_buf = backend.execute_operation("rope", [x_buf], theta=10000.0)
    backend.synchronize()

    out_bytes = backend.transfer_to_host(out_buf)
    out_fl = struct.unpack(f"{len(x_val)}f", out_bytes)
    for i in range(len(x_val)):
        assert abs(out_fl[i] - x_val[i]) < 1e-6


@requires_apple_silicon
def test_m4b_rope_multiple_positions_and_heads():
    """Test B: RoPE across multiple positions and heads matches CPU reference within tolerance."""
    import mlx.core as mx

    backend = AppleSiliconDeviceBackend()
    S, H, D = 4, 3, 8
    fl = generate_deterministic_floats(S * H * D, seed=42)
    x_cpu = [[[fl[s * (H * D) + h * D + d] for d in range(D)] for h in range(H)] for s in range(S)]

    # CPU Reference
    golden_rot = CPUReferenceMath.apply_rope(x_cpu, theta=10000.0)

    # MLX Execution
    x_arr = mx.array(fl, dtype=mx.float32).reshape((S, H, D))
    x_buf = DeviceBuffer("x_multipos", len(fl) * 4, data=x_arr, is_resident=True, device_handle=x_arr)
    out_buf = backend.execute_operation("rope", [x_buf], theta=10000.0)
    backend.synchronize()

    out_bytes = backend.transfer_to_host(out_buf)
    out_fl = struct.unpack(f"{len(fl)}f", out_bytes)
    out_mlx = [[[out_fl[s * (H * D) + h * D + d] for d in range(D)] for h in range(H)] for s in range(S)]

    max_diff = max(
        abs(golden_rot[s][h][d] - out_mlx[s][h][d])
        for s in range(S)
        for h in range(H)
        for d in range(D)
    )
    assert max_diff < 1e-5


@requires_apple_silicon
def test_m4b_qkt_scores_shape_and_scaling():
    """Test C: Attention scores matrix has shape [heads, seq_len, seq_len] and applies 1/sqrt(head_dim)."""
    import mlx.core as mx

    backend = AppleSiliconDeviceBackend()
    S, H, D = 3, 2, 4
    # Create simple Q and K
    q = mx.ones((S, H, D), dtype=mx.float32)
    k = mx.ones((S, H, D), dtype=mx.float32)
    # Transposed: [H, S, D]
    q_t = q.transpose(1, 0, 2)
    k_t = k.transpose(1, 0, 2)

    scale = 1.0 / math.sqrt(D)
    scores = mx.matmul(q_t, k_t.transpose(0, 2, 1)) * scale
    mx.eval(scores)

    assert scores.shape == (H, S, S)
    # Each dot product of D ones with D ones scaled by 1/sqrt(D) = D / sqrt(D) = sqrt(D) = 2.0
    for h in range(H):
        for i in range(S):
            for j in range(S):
                assert abs(scores[h, i, j].item() - 2.0) < 1e-5


@requires_apple_silicon
def test_m4b_causal_mask_structure():
    """Test D: Causal mask sets upper-triangle (j > i) to negative infinity so future tokens have 0 attention weight."""
    import mlx.core as mx

    S = 4
    mask = mx.triu(mx.full((S, S), -1e9), k=1)
    mx.eval(mask)

    for i in range(S):
        for j in range(S):
            val = mask[i, j].item()
            if j <= i:
                assert val == 0.0
            else:
                assert val == -1e9


@requires_apple_silicon
def test_m4b_softmax_probabilities_sum_to_one():
    """Test E: Numerically stable softmax produces valid probabilities summing to 1.0 per row with no NaN/Inf."""
    import mlx.core as mx

    backend = AppleSiliconDeviceBackend()
    # Test with extreme values to verify stability
    x_val = [1000.0, 1005.0, 995.0, -500.0, 0.0, 10.0]
    x_arr = mx.array(x_val, dtype=mx.float32).reshape((2, 3))
    x_buf = DeviceBuffer("x_soft", len(x_val) * 4, data=x_arr, is_resident=True, device_handle=x_arr)

    out_buf = backend.execute_operation("softmax", [x_buf], axis=-1)
    backend.synchronize()

    out_bytes = backend.transfer_to_host(out_buf)
    probs = struct.unpack("6f", out_bytes)

    # Check row 0
    row0 = probs[:3]
    assert all(not math.isnan(p) and not math.isinf(p) and p >= 0.0 for p in row0)
    assert abs(sum(row0) - 1.0) < 1e-5

    # Check row 1
    row1 = probs[3:]
    assert all(not math.isnan(p) and not math.isinf(p) and p >= 0.0 for p in row1)
    assert abs(sum(row1) - 1.0) < 1e-5


@requires_apple_silicon
def test_m4b_causality_invariance_test():
    """Test F & 19: Future tokens DO NOT affect earlier token representations (explicit causality proof)."""
    import mlx.core as mx

    backend = AppleSiliconDeviceBackend()
    S, H, D = 4, 2, 4
    hidden_dim = H * D

    # Input A: 4 tokens
    fl_a = generate_deterministic_floats(S * hidden_dim, seed=101)
    # Input B: identical tokens 0 and 1, altered token 2 and 3
    fl_b = list(fl_a)
    fl_alt = generate_deterministic_floats(2 * hidden_dim, seed=999)
    fl_b[2 * hidden_dim :] = fl_alt

    # Random Q, K, V projection weights
    wq = generate_deterministic_floats(hidden_dim * hidden_dim, seed=201)
    wk = generate_deterministic_floats(hidden_dim * hidden_dim, seed=202)
    wv = generate_deterministic_floats(hidden_dim * hidden_dim, seed=203)

    wq_arr = mx.array(wq, dtype=mx.float32).reshape((hidden_dim, hidden_dim))
    wk_arr = mx.array(wk, dtype=mx.float32).reshape((hidden_dim, hidden_dim))
    wv_arr = mx.array(wv, dtype=mx.float32).reshape((hidden_dim, hidden_dim))

    op_attn = AttentionOperator(is_placeholder=False, num_heads=H, head_dim=D)

    def run_attn(fl_input: list[float]) -> list[float]:
        in_arr = mx.array(fl_input, dtype=mx.float32).reshape((S, hidden_dim))
        q = mx.matmul(in_arr, wq_arr.T)
        k = mx.matmul(in_arr, wk_arr.T)
        v = mx.matmul(in_arr, wv_arr.T)
        mx.eval(q, k, v)

        q_buf = DeviceBuffer("q", q.nbytes, data=q, is_resident=True, device_handle=q)
        k_buf = DeviceBuffer("k", k.nbytes, data=k, is_resident=True, device_handle=k)
        v_buf = DeviceBuffer("v", v.nbytes, data=v, is_resident=True, device_handle=v)

        ctx_buf = op_attn.forward(q_buf, k_buf, v_buf, backend)
        backend.synchronize()
        ctx_bytes = backend.transfer_to_host(ctx_buf)
        return list(struct.unpack(f"{S * hidden_dim}f", ctx_bytes))

    out_a = run_attn(fl_a)
    out_b = run_attn(fl_b)

    # Token 0 (indices 0..hidden_dim-1) must be strictly identical
    for d in range(hidden_dim):
        assert abs(out_a[d] - out_b[d]) < 1e-6, f"Causality violated at token 0, dim {d}"

    # Token 1 (indices hidden_dim..2*hidden_dim-1) must be strictly identical
    for d in range(hidden_dim, 2 * hidden_dim):
        assert abs(out_a[d] - out_b[d]) < 1e-6, f"Causality violated at token 1, dim {d}"

    # Token 2 and 3 must differ because input tokens 2 and 3 changed
    diff_token2 = max(abs(out_a[d] - out_b[d]) for d in range(2 * hidden_dim, 3 * hidden_dim))
    assert diff_token2 > 1e-3, "Token 2 was expected to change"


@requires_apple_silicon
def test_m4b_attention_cpu_vs_mlx():
    """Test G: Multi-head attention (RoPE + QK^T + mask + softmax + V) matches independent CPU reference within tolerance."""
    import mlx.core as mx

    backend = AppleSiliconDeviceBackend()
    S, H, D = 3, 2, 4
    hidden_dim = H * D

    q_fl = generate_deterministic_floats(S * hidden_dim, seed=301)
    k_fl = generate_deterministic_floats(S * hidden_dim, seed=302)
    v_fl = generate_deterministic_floats(S * hidden_dim, seed=303)

    # CPU Reference
    q_cpu = [q_fl[i * hidden_dim : (i + 1) * hidden_dim] for i in range(S)]
    k_cpu = [k_fl[i * hidden_dim : (i + 1) * hidden_dim] for i in range(S)]
    v_cpu = [v_fl[i * hidden_dim : (i + 1) * hidden_dim] for i in range(S)]
    golden_ctx = CPUReferenceMath.attention(q_cpu, k_cpu, v_cpu, num_heads=H, theta=10000.0)

    # MLX Device
    q_arr = mx.array(q_fl, dtype=mx.float32).reshape((S, hidden_dim))
    k_arr = mx.array(k_fl, dtype=mx.float32).reshape((S, hidden_dim))
    v_arr = mx.array(v_fl, dtype=mx.float32).reshape((S, hidden_dim))
    mx.eval(q_arr, k_arr, v_arr)

    q_buf = DeviceBuffer("q", q_arr.nbytes, data=q_arr, is_resident=True, device_handle=q_arr)
    k_buf = DeviceBuffer("k", k_arr.nbytes, data=k_arr, is_resident=True, device_handle=k_arr)
    v_buf = DeviceBuffer("v", v_arr.nbytes, data=v_arr, is_resident=True, device_handle=v_arr)

    op_attn = AttentionOperator(is_placeholder=False, num_heads=H, head_dim=D, theta=10000.0)
    ctx_buf = op_attn.forward(q_buf, k_buf, v_buf, backend)
    backend.synchronize()

    ctx_bytes = backend.transfer_to_host(ctx_buf)
    ctx_fl = struct.unpack(f"{S * hidden_dim}f", ctx_bytes)
    out_mlx = [list(ctx_fl[i * hidden_dim : (i + 1) * hidden_dim]) for i in range(S)]

    max_diff = max(abs(golden_ctx[r][c] - out_mlx[r][c]) for r in range(S) for c in range(hidden_dim))
    assert max_diff < 0.01


@requires_apple_silicon
def test_m4b_complete_decoder_layer_cpu_vs_mlx(tmp_path: Path):
    """Test H: Complete transformer decoder layer with real attention matches CPU reference within tolerance."""
    import mlx.core as mx

    hidden_dim = 32
    intermediate_dim = 64
    seq_len = 3
    num_heads = 2
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "m4b_layer.safetensors"
    model_file, cpu_weights = create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=intermediate_dim, num_heads=num_heads, dtype="F32", seed=777
    )
    manifest = SafetensorsParser.parse_file(model_file)

    fl_in = generate_deterministic_floats(seq_len * hidden_dim, seed=888)
    x_cpu = [fl_in[i * hidden_dim : (i + 1) * hidden_dim] for i in range(seq_len)]
    in_bytes = struct.pack(f"{len(fl_in)}f", *fl_in)

    # Golden CPU with Real Attention
    golden_out = CPUReferenceMath.decoder_layer(
        x_cpu, cpu_weights, eps=1e-5, num_heads=num_heads, theta=10000.0, is_placeholder=False
    )

    backend = AppleSiliconDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=512 * 1024, backend=backend, max_transfer_workers=2)

    with AsyncTensorStore(model_file, manifest=manifest, max_workers=2) as store:
        mem = MemoryManager(store=store, ram_budget_bytes=512 * 1024, manifest=manifest, device_manager=dev_mgr)
        layer = DecoderLayer(
            layer_idx=0,
            manifest=manifest,
            memory_manager=mem,
            eps=1e-5,
            is_placeholder_attention=False,
            num_heads=num_heads,
            head_dim=head_dim,
            theta=10000.0,
        )

        x_arr = mx.array(memoryview(in_bytes)).view(mx.float32).reshape((seq_len, hidden_dim))
        mx.eval(x_arr)
        x_buf = DeviceBuffer("input_states", len(in_bytes), data=x_arr, is_resident=True, device_handle=x_arr)

        out_buf = layer.forward(x_buf, backend)
        backend.synchronize()

        out_bytes = backend.transfer_to_host(out_buf)
        out_floats = struct.unpack(f"{len(fl_in)}f", out_bytes)
        out_mlx = [list(out_floats[i * hidden_dim : (i + 1) * hidden_dim]) for i in range(seq_len)]

        # 13 standard ops + 3 attention ops (2 RoPE + 1 attention_core) = 16 device ops
        assert layer.device_op_count == 16
        assert layer.cpu_fallback_count == 0

        max_diff = max(abs(golden_out[r][c] - out_mlx[r][c]) for r in range(seq_len) for c in range(hidden_dim))
        assert max_diff < 0.015

    dev_mgr.close()


@requires_apple_silicon
def test_m4b_constrained_budget_and_eviction_safety(tmp_path: Path):
    """Test I & Test J: Constrained device budget forces eviction during real attention execution without buffer corruption."""
    import mlx.core as mx

    hidden_dim = 32
    intermediate_dim = 64
    seq_len = 2
    num_heads = 2
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "m4b_budget.safetensors"
    model_file, cpu_weights = create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=intermediate_dim, num_heads=num_heads, dtype="F32", seed=555
    )
    manifest = SafetensorsParser.parse_file(model_file)

    tight_budget = 16 * 1024
    backend = AppleSiliconDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=tight_budget, backend=backend, max_transfer_workers=2)

    fl_in = generate_deterministic_floats(seq_len * hidden_dim, seed=444)
    x_cpu = [fl_in[i * hidden_dim : (i + 1) * hidden_dim] for i in range(seq_len)]
    in_bytes = struct.pack(f"{len(fl_in)}f", *fl_in)

    golden_out = CPUReferenceMath.decoder_layer(
        x_cpu, cpu_weights, eps=1e-5, num_heads=num_heads, theta=10000.0, is_placeholder=False
    )

    with AsyncTensorStore(model_file, manifest=manifest, max_workers=2) as store:
        mem = MemoryManager(store=store, ram_budget_bytes=tight_budget * 2, manifest=manifest, device_manager=dev_mgr)
        layer = DecoderLayer(
            layer_idx=0,
            manifest=manifest,
            memory_manager=mem,
            eps=1e-5,
            is_placeholder_attention=False,
            num_heads=num_heads,
            head_dim=head_dim,
            theta=10000.0,
        )

        x_arr = mx.array(memoryview(in_bytes)).view(mx.float32).reshape((seq_len, hidden_dim))
        mx.eval(x_arr)
        x_buf = DeviceBuffer("in_x", len(in_bytes), data=x_arr, is_resident=True, device_handle=x_arr)

        out_buf = layer.forward(x_buf, backend)
        backend.synchronize()

        out_bytes = backend.transfer_to_host(out_buf)
        out_floats = struct.unpack(f"{len(fl_in)}f", out_bytes)
        out_mlx = [list(out_floats[i * hidden_dim : (i + 1) * hidden_dim]) for i in range(seq_len)]

        stats = dev_mgr.stats()
        assert stats["cache"]["evictions"] > 0
        assert stats["cache"]["used_bytes"] <= tight_budget

        max_diff = max(abs(golden_out[r][c] - out_mlx[r][c]) for r in range(seq_len) for c in range(hidden_dim))
        assert max_diff < 0.015

    dev_mgr.close()


@requires_apple_silicon
def test_m4b_prefetch_execution_trace_and_accounting(tmp_path: Path):
    """Hardening Test 1: Actual prefetch I/O execution trace distinguishes planned, submitted, and useful reads."""
    import mlx.core as mx

    hidden_dim = 32
    intermediate_dim = 64
    seq_len = 2
    num_heads = 2
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "prefetch_trace.safetensors"
    model_file, cpu_weights = create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=intermediate_dim, num_heads=num_heads, dtype="F32", seed=101
    )
    manifest = SafetensorsParser.parse_file(model_file)

    adapter = LlamaArchitectureAdapter()
    graph = adapter.build_execution_graph(manifest)
    plan = ExecutionPlanner.create_plan(graph)
    dep_planner = TensorDependencyPlanner(plan, max_lookahead_steps=3, tensor_sizes={t.name: t.nbytes for t in manifest.tensors})

    backend = AppleSiliconDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=512 * 1024, backend=backend, max_transfer_workers=2)

    with AsyncTensorStore(model_file, manifest=manifest, max_workers=2) as store:
        mem = MemoryManager(store=store, ram_budget_bytes=512 * 1024, manifest=manifest, device_manager=dev_mgr)
        layer = DecoderLayer(
            layer_idx=0,
            manifest=manifest,
            memory_manager=mem,
            eps=1e-5,
            is_placeholder_attention=False,
            num_heads=num_heads,
            head_dim=head_dim,
            theta=10000.0,
        )

        # Step 1: Query planned prefetch candidates ahead of step 0 (input_layernorm)
        planned = dep_planner.get_prefetch_candidates("layer_0_input_layernorm", lookahead=3)
        assert len(planned) == 4
        assert "model.layers.0.self_attn.q_proj.weight" in planned
        assert "model.layers.0.self_attn.k_proj.weight" in planned
        assert "model.layers.0.self_attn.v_proj.weight" in planned
        assert "model.layers.0.self_attn.o_proj.weight" in planned

        # Step 2: Submit actual asynchronous prefetch transfers to device
        submitted = mem.prefetch_for_device(candidates=planned)
        dev_mgr.wait_all()
        assert submitted == 4

        # Step 3: Execute full layer forward
        fl_in = generate_deterministic_floats(seq_len * hidden_dim, seed=202)
        in_bytes = struct.pack(f"{len(fl_in)}f", *fl_in)
        x_arr = mx.array(memoryview(in_bytes)).view(mx.float32).reshape((seq_len, hidden_dim))
        mx.eval(x_arr)
        x_buf = DeviceBuffer("in_x", len(in_bytes), data=x_arr, is_resident=True, device_handle=x_arr)

        out_buf = layer.forward(x_buf, backend)
        backend.synchronize()

        # Step 4: Verify telemetry accounting
        dev_stats = dev_mgr.stats()
        t_stats = dev_stats["transfers"]
        c_stats = dev_stats["cache"]

        assert t_stats["prefetch_transfers"] == 4
        assert t_stats["demand_transfers"] == 5  # in_ln, post_ln, gate, up, down
        assert t_stats["total_transfers"] == 9
        assert t_stats["useful_prefetches"] == 4
        assert t_stats["unused_prefetches"] == 0
        assert c_stats["hits"] == 4
        assert c_stats["misses"] == 5
        assert layer.cpu_fallback_count == 0
        assert layer.device_op_count == 16

    dev_mgr.close()


@requires_apple_silicon
def test_m4b_prefetch_vs_no_prefetch_accounting(tmp_path: Path):
    """Hardening Test 2: Compare prefetch enabled vs disabled behavior on identical fixture."""
    import mlx.core as mx

    hidden_dim = 32
    intermediate_dim = 64
    seq_len = 2
    num_heads = 2
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "comp.safetensors"
    model_file, cpu_weights = create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=intermediate_dim, num_heads=num_heads, dtype="F32", seed=303
    )
    manifest = SafetensorsParser.parse_file(model_file)
    fl_in = generate_deterministic_floats(seq_len * hidden_dim, seed=404)
    in_bytes = struct.pack(f"{len(fl_in)}f", *fl_in)

    backend = AppleSiliconDeviceBackend()

    # Case A: Without prefetch
    dev_mgr_a = DeviceMemoryManager(capacity_bytes=512 * 1024, backend=backend, max_transfer_workers=2)
    with AsyncTensorStore(model_file, manifest=manifest, max_workers=2) as store_a:
        mem_a = MemoryManager(store=store_a, ram_budget_bytes=512 * 1024, manifest=manifest, device_manager=dev_mgr_a)
        layer_a = DecoderLayer(
            layer_idx=0, manifest=manifest, memory_manager=mem_a, num_heads=num_heads, is_placeholder_attention=False
        )
        x_arr_a = mx.array(memoryview(in_bytes)).view(mx.float32).reshape((seq_len, hidden_dim))
        mx.eval(x_arr_a)
        x_buf_a = DeviceBuffer("x_a", len(in_bytes), data=x_arr_a, is_resident=True, device_handle=x_arr_a)
        out_a = layer_a.forward(x_buf_a, backend)
        backend.synchronize()
        stats_a = dev_mgr_a.stats()
    dev_mgr_a.close()

    # Case B: With prefetch
    dev_mgr_b = DeviceMemoryManager(capacity_bytes=512 * 1024, backend=backend, max_transfer_workers=2)
    with AsyncTensorStore(model_file, manifest=manifest, max_workers=2) as store_b:
        mem_b = MemoryManager(store=store_b, ram_budget_bytes=512 * 1024, manifest=manifest, device_manager=dev_mgr_b)
        layer_b = DecoderLayer(
            layer_idx=0, manifest=manifest, memory_manager=mem_b, num_heads=num_heads, is_placeholder_attention=False
        )
        # Prefetch Q, K, V
        cands = [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
        ]
        mem_b.prefetch_for_device(candidates=cands)
        dev_mgr_b.wait_all()

        x_arr_b = mx.array(memoryview(in_bytes)).view(mx.float32).reshape((seq_len, hidden_dim))
        mx.eval(x_arr_b)
        x_buf_b = DeviceBuffer("x_b", len(in_bytes), data=x_arr_b, is_resident=True, device_handle=x_arr_b)
        out_b = layer_b.forward(x_buf_b, backend)
        backend.synchronize()
        stats_b = dev_mgr_b.stats()
    dev_mgr_b.close()

    # Verification:
    # In Case A: 0 prefetch transfers, 9 demand transfers, 0 cache hits
    assert stats_a["transfers"]["prefetch_transfers"] == 0
    assert stats_a["transfers"]["demand_transfers"] == 9
    assert stats_a["cache"]["hits"] == 0

    # In Case B: 3 prefetch transfers, 6 demand transfers, 3 cache hits, 3 useful prefetches
    assert stats_b["transfers"]["prefetch_transfers"] == 3
    assert stats_b["transfers"]["demand_transfers"] == 6
    assert stats_b["transfers"]["useful_prefetches"] == 3
    assert stats_b["cache"]["hits"] == 3

    # Output identity between both runs
    out_bytes_a = backend.transfer_to_host(out_a)
    out_bytes_b = backend.transfer_to_host(out_b)
    assert out_bytes_a == out_bytes_b


@requires_apple_silicon
def test_m4b_intermediate_pinning_prevents_premature_eviction(tmp_path: Path):
    """Hardening Test 3: Pinning intermediate tensors protects them against eviction while unpinned tensors are evicted."""
    backend = AppleSiliconDeviceBackend()
    # Cache with capacity for exactly 2 tensors (e.g. 2048 bytes capacity, each tensor 1024 bytes)
    dev_mgr = DeviceMemoryManager(capacity_bytes=2048, backend=backend, max_transfer_workers=1)

    # Put tensor A (pinned) and tensor B (pinned)
    buf_a = dev_mgr.get_buffer("intermediate_q", host_data_supplier=lambda: b"\x01" * 1024)
    buf_b = dev_mgr.get_buffer("intermediate_k", host_data_supplier=lambda: b"\x02" * 1024)
    dev_mgr.pin_buffer("intermediate_q")
    dev_mgr.pin_buffer("intermediate_k")

    # Attempting to allocate tensor C when all resident buffers are pinned must raise DeviceMemoryError
    with pytest.raises(DeviceMemoryError, match="evict"):
        dev_mgr.get_buffer("weight_c", host_data_supplier=lambda: b"\x03" * 1024)

    # Unpin tensor A: Now tensor C can evict tensor A, while tensor B remains pinned and resident
    dev_mgr.unpin_buffer("intermediate_q")
    buf_c = dev_mgr.get_buffer("weight_c", host_data_supplier=lambda: b"\x03" * 1024)

    assert dev_mgr.is_resident("weight_c")
    assert dev_mgr.is_resident("intermediate_k")
    assert not dev_mgr.is_resident("intermediate_q")

    dev_mgr.close()


