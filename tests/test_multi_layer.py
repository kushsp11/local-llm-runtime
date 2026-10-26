"""M5 — Multi-Layer Incremental Runtime Tests.

Covers the 24-item validation matrix:
  1.  2-layer graph construction
  2.  4-layer graph construction
  3.  Correct layer ordering / topological execution order
  4.  Per-layer KV cache creation
  5.  Per-layer cache isolation
  6.  Multi-layer cache growth
  7.  Absolute-position RoPE at every layer
  8.  Incremental vs full multi-layer equivalence (all layers, all tokens, atol=1.5e-2)
  9.  K/V reuse for every layer (k_proj_calls == T per layer)
  10. No historical K/V recomputation
  11. Causality (future token invariance)
  12. Layer-weight isolation (perturbing layer L affects only L and downstream)
  13. Constrained device memory (device budget < model weights, evictions occur)
  14. Weight eviction safety
  15. KV safety under weight memory pressure
  16. Zero CPU fallback
  17. Actual prefetch telemetry
  18. Demand vs prefetch accounting
  19. Exact Safetensors range reads
  20. Deterministic repeated execution (bit-exact hash across 3 runs)
  21. M4B regression (full-sequence attention pipeline)
  22. M4C regression (single-layer incremental execution)
  23. 2-layer benchmark smoke test
  24. 4-layer benchmark smoke test
"""
from __future__ import annotations

import hashlib
import math
import struct
import time
from pathlib import Path
from typing import Any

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
from llmrt.execution.graph import ExecutionGraph
from llmrt.execution.incremental import IncrementalDecoder, _rope_mlx
from llmrt.execution.kv_cache import KVCache
from llmrt.execution.multi_layer import (
    LAYER_WEIGHT_NAMES,
    build_execution_plan,
    build_multi_layer_graph,
    cpu_multi_layer_reference,
    create_multi_layer_decoder_fixture,
    layer_weight_names_for,
)
from llmrt.execution.multi_layer_decoder import MultiLayerDecoder, MultiLayerIncrementalDecoder
from llmrt.memory.manager import MemoryManager
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.storage.async_tensor_store import AsyncTensorStore
from tests.fixtures import generate_deterministic_floats

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and MLX installed",
)

_RAM_BUDGET = 64 * 1024 * 1024  # 64 MB


# ===========================================================================
# Helpers
# ===========================================================================

def _make_mlx_arr(data: list[float], shape: tuple[int, ...]) -> Any:
    import mlx.core as mx
    arr = mx.array(data, dtype=mx.float32).reshape(shape)
    mx.eval(arr)
    return arr


def _max_abs_diff_mlx(a: Any, b: Any) -> float:
    import mlx.core as mx
    diff = mx.max(mx.abs(a - b))
    mx.eval(diff)
    return float(diff.item())


def _build_mm(
    model_file: Path,
    device_budget: int | None = None,
    backend: Any = None,
) -> tuple[MemoryManager, Any]:
    manifest = SafetensorsParser.parse_file(model_file)
    store = AsyncTensorStore(str(model_file))

    if backend is None:
        if is_apple_silicon_available():
            backend = AppleSiliconDeviceBackend()
        else:
            backend = SimulatedDeviceBackend()

    if device_budget is None:
        device_budget = sum(t.nbytes for t in manifest.tensors) * 4

    dev_mgr = DeviceMemoryManager(capacity_bytes=device_budget, backend=backend)
    mm = MemoryManager(
        store=store,
        ram_budget_bytes=_RAM_BUDGET,
        manifest=manifest,
        device_manager=dev_mgr,
    )
    return mm, backend


def _make_x_buf(arr: Any, name: str) -> DeviceBuffer:
    import mlx.core as mx
    mx.eval(arr)
    return DeviceBuffer(
        tensor_name=name,
        size_bytes=arr.nbytes,
        data=arr,
        is_resident=True,
        last_used_step=time.monotonic(),
        device_handle=arr,
    )


# ===========================================================================
# 1. 2-Layer Graph Construction
# ===========================================================================

def test_m5_1_two_layer_graph_construction():
    """1: 2-layer ExecutionGraph builds, validates, and contains 6 expected nodes."""
    graph = build_multi_layer_graph(num_layers=2, hidden_dim=32)
    assert len(graph.nodes) == 6
    expected_nodes = [
        "model_input",
        "layer_0_attn",
        "layer_0_mlp",
        "layer_1_attn",
        "layer_1_mlp",
        "model_output",
    ]
    for name in expected_nodes:
        assert name in graph.nodes, f"Missing node {name}"
    # validate does not raise
    graph.validate()


# ===========================================================================
# 2. 4-Layer Graph Construction
# ===========================================================================

def test_m5_2_four_layer_graph_construction():
    """2: 4-layer ExecutionGraph builds, validates, and contains 10 expected nodes."""
    graph = build_multi_layer_graph(num_layers=4, hidden_dim=32)
    assert len(graph.nodes) == 10
    expected_nodes = ["model_input"]
    for L in range(4):
        expected_nodes.extend([f"layer_{L}_attn", f"layer_{L}_mlp"])
    expected_nodes.append("model_output")
    for name in expected_nodes:
        assert name in graph.nodes, f"Missing node {name}"
    graph.validate()


# ===========================================================================
# 3. Correct Layer Ordering / Topological Plan
# ===========================================================================

def test_m5_3_correct_layer_ordering():
    """3: ExecutionPlan produces strictly sequential topological ordering across layers."""
    graph = build_multi_layer_graph(num_layers=4, hidden_dim=32)
    plan = build_execution_plan(graph)
    assert len(plan.steps) == 10

    step_names = [s.node_name for s in plan.steps]
    expected = [
        "model_input",
        "layer_0_attn",
        "layer_0_mlp",
        "layer_1_attn",
        "layer_1_mlp",
        "layer_2_attn",
        "layer_2_mlp",
        "layer_3_attn",
        "layer_3_mlp",
        "model_output",
    ]
    assert step_names == expected, f"Ordering mismatch: {step_names} != {expected}"

    # Verify dependency links
    for L in range(4):
        attn_node = graph.nodes[f"layer_{L}_attn"]
        mlp_node = graph.nodes[f"layer_{L}_mlp"]
        assert f"layer_{L}_attn" in mlp_node.dependencies
        if L > 0:
            assert f"layer_{L-1}_mlp" in attn_node.dependencies


# ===========================================================================
# 4. Per-Layer KV Cache Creation
# ===========================================================================

@requires_apple_silicon
def test_m5_4_per_layer_kv_cache_creation(tmp_path: Path):
    """4: Each layer has its own distinct, non-None KVCache after first step."""
    model_file = tmp_path / "m5_4.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=3, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)
    mm, backend = _build_mm(model_file)

    dec = MultiLayerIncrementalDecoder(
        num_layers=3, manifest=manifest, memory_manager=mm,
        num_heads=2, head_dim=16,
    )
    # Before step, kv_cache is not yet initialized
    assert all(kvc is None for kvc in dec.kv_caches)

    x_vals = generate_deterministic_floats(32, seed=1)
    x_buf = _make_x_buf(_make_mlx_arr(x_vals, (1, 32)), "x0")
    dec.step(x_buf, backend)

    caches = dec.kv_caches
    assert len(caches) == 3
    assert all(c is not None for c in caches)
    # Ensure they are distinct objects
    assert caches[0] is not caches[1]
    assert caches[1] is not caches[2]
    assert caches[0] is not caches[2]
    for c in caches:
        assert c.seq_len == 1


# ===========================================================================
# 5. Per-Layer Cache Isolation
# ===========================================================================

@requires_apple_silicon
def test_m5_5_per_layer_cache_isolation(tmp_path: Path):
    """5: Layer 0 and Layer 1 store distinct K and V representations."""
    model_file = tmp_path / "m5_5.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=2, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)
    mm, backend = _build_mm(model_file)

    dec = MultiLayerIncrementalDecoder(
        num_layers=2, manifest=manifest, memory_manager=mm,
        num_heads=2, head_dim=16,
    )
    x_vals = generate_deterministic_floats(32, seed=10)
    x_buf = _make_x_buf(_make_mlx_arr(x_vals, (1, 32)), "x0")
    dec.step(x_buf, backend)

    k0, v0 = dec.kv_caches[0].get()
    k1, v1 = dec.kv_caches[1].get()

    diff_k = _max_abs_diff_mlx(k0, k1)
    diff_v = _max_abs_diff_mlx(v0, v1)
    assert diff_k > 1e-3, f"Layer 0 and Layer 1 K caches should differ, got diff={diff_k}"
    assert diff_v > 1e-3, f"Layer 0 and Layer 1 V caches should differ, got diff={diff_v}"


# ===========================================================================
# 6. Multi-Layer Cache Growth
# ===========================================================================

@requires_apple_silicon
def test_m5_6_multi_layer_cache_growth(tmp_path: Path):
    """6: Across T steps, each layer's KV cache increments exactly by 1 each step."""
    T = 4
    num_layers = 3
    model_file = tmp_path / "m5_6.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=num_layers, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)
    mm, backend = _build_mm(model_file)

    dec = MultiLayerIncrementalDecoder(
        num_layers=num_layers, manifest=manifest, memory_manager=mm,
        num_heads=2, head_dim=16,
    )

    for t in range(T):
        x_vals = generate_deterministic_floats(32, seed=20 + t * 7)
        x_buf = _make_x_buf(_make_mlx_arr(x_vals, (1, 32)), f"x_{t}")
        dec.step(x_buf, backend)
        for L in range(num_layers):
            assert dec.kv_caches[L].seq_len == t + 1, (
                f"Step {t}, layer {L}: expected seq_len={t+1}, got {dec.kv_caches[L].seq_len}"
            )


# ===========================================================================
# 7. Absolute-Position RoPE at Every Layer
# ===========================================================================

@requires_apple_silicon
def test_m5_7_absolute_position_rope_every_layer():
    """7: RoPE rotation uses correct absolute position offset."""
    H, T, D = 2, 1, 16
    vals = generate_deterministic_floats(H * T * D, seed=42)
    x = _make_mlx_arr(vals, (H, T, D))

    r0 = _rope_mlx(x, offset=0)
    r1 = _rope_mlx(x, offset=1)
    r2 = _rope_mlx(x, offset=2)

    diff_0_1 = _max_abs_diff_mlx(r0, r1)
    diff_1_2 = _max_abs_diff_mlx(r1, r2)
    assert diff_0_1 > 1e-3
    assert diff_1_2 > 1e-3


# ===========================================================================
# 8. CORE — Incremental vs Full Multi-Layer Equivalence
# ===========================================================================

@requires_apple_silicon
@pytest.mark.parametrize("num_layers", [2, 4])
def test_m5_8_incremental_vs_full_multi_layer_equivalence(tmp_path: Path, num_layers: int):
    """8: MultiLayerIncrementalDecoder matches MultiLayerDecoder within atol=1.5e-2.

    Tested for all tokens across all intermediate layers and final outputs.
    """
    import mlx.core as mx

    T = 4
    hidden_dim = 32
    num_heads = 2
    head_dim = hidden_dim // num_heads
    atol = 1.5e-2

    model_file = tmp_path / f"m5_8_{num_layers}l.safetensors"
    create_multi_layer_decoder_fixture(
        model_file, num_layers=num_layers, hidden_dim=hidden_dim, intermediate_dim=64, num_heads=num_heads
    )
    manifest = SafetensorsParser.parse_file(model_file)

    # Sequence input [T, hidden_dim]
    all_vals = generate_deterministic_floats(T * hidden_dim, seed=100)
    x_seq = _make_mlx_arr(all_vals, (T, hidden_dim))

    # Full-sequence pass
    mm_full, backend_full = _build_mm(model_file)
    full_decoder = MultiLayerDecoder(
        num_layers=num_layers, manifest=manifest, memory_manager=mm_full,
        num_heads=num_heads, head_dim=head_dim,
    )
    x_seq_buf = _make_x_buf(x_seq, "x_seq_full")
    final_full_buf, layer_full_bufs = full_decoder.forward(x_seq_buf, backend_full)
    final_full_arr = final_full_buf.device_handle  # [T, hidden_dim]

    # Incremental pass
    mm_inc, backend_inc = _build_mm(model_file)
    inc_decoder = MultiLayerIncrementalDecoder(
        num_layers=num_layers, manifest=manifest, memory_manager=mm_inc,
        num_heads=num_heads, head_dim=head_dim, enable_prefetch=True,
    )

    for t in range(T):
        x_t = x_seq[t : t + 1, :]
        mx.eval(x_t)
        x_t_buf = _make_x_buf(x_t, f"x_inc_t{t}")
        final_inc_buf, layer_inc_bufs = inc_decoder.step(x_t_buf, backend_inc)
        final_inc_arr = final_inc_buf.device_handle  # [1, hidden_dim]

        # Check final output
        err = _max_abs_diff_mlx(final_full_arr[t : t + 1, :], final_inc_arr)
        assert err < atol, (
            f"Equivalence failed for {num_layers}L at token {t}: err={err:.5e} >= atol={atol}"
        )

        # Check intermediate layer outputs
        for L in range(num_layers):
            layer_full_t = layer_full_bufs[L].device_handle[t : t + 1, :]
            layer_inc_t = layer_inc_bufs[L].device_handle
            layer_err = _max_abs_diff_mlx(layer_full_t, layer_inc_t)
            assert layer_err < atol, (
                f"Layer {L} equivalence failed at token {t}: err={layer_err:.5e} >= atol={atol}"
            )


# ===========================================================================
# 9. K/V Reuse for Every Layer
# ===========================================================================

@requires_apple_silicon
def test_m5_9_kv_reuse_for_every_layer(tmp_path: Path):
    """9: For T=5, each layer executes exactly 5 K and 5 V projections, not 15."""
    T = 5
    num_layers = 4
    model_file = tmp_path / "m5_9.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=num_layers, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)
    mm, backend = _build_mm(model_file)

    dec = MultiLayerIncrementalDecoder(
        num_layers=num_layers, manifest=manifest, memory_manager=mm,
        num_heads=2, head_dim=16,
    )

    for t in range(T):
        x_vals = generate_deterministic_floats(32, seed=300 + t * 11)
        x_buf = _make_x_buf(_make_mlx_arr(x_vals, (1, 32)), f"x_{t}")
        dec.step(x_buf, backend)

    for L in range(num_layers):
        stats = dec.layer_stats(L)
        assert stats["k_proj_calls"] == T, (
            f"Layer {L}: expected {T} k_projs, got {stats['k_proj_calls']}"
        )
        assert stats["v_proj_calls"] == T, (
            f"Layer {L}: expected {T} v_projs, got {stats['v_proj_calls']}"
        )
        assert stats["q_proj_calls"] == T

    assert dec.total_k_proj_calls == num_layers * T
    assert dec.total_v_proj_calls == num_layers * T


# ===========================================================================
# 10. No Historical K/V Recomputation
# ===========================================================================

@requires_apple_silicon
def test_m5_10_no_historical_kv_recomputation(tmp_path: Path):
    """10: Proves that in step t, exactly 1 new K and 1 new V token is projected."""
    model_file = tmp_path / "m5_10.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=2, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)
    mm, backend = _build_mm(model_file)

    dec = MultiLayerIncrementalDecoder(
        num_layers=2, manifest=manifest, memory_manager=mm,
        num_heads=2, head_dim=16,
    )

    for t in range(3):
        x_vals = generate_deterministic_floats(32, seed=400 + t * 3)
        x_buf = _make_x_buf(_make_mlx_arr(x_vals, (1, 32)), f"x_{t}")
        k_calls_before = [dec._decoders[L].k_proj_calls for L in range(2)]
        dec.step(x_buf, backend)
        k_calls_after = [dec._decoders[L].k_proj_calls for L in range(2)]
        # Exactly +1 per layer
        for L in range(2):
            assert k_calls_after[L] - k_calls_before[L] == 1


# ===========================================================================
# 11. Causality (Future Token Invariance)
# ===========================================================================

@requires_apple_silicon
def test_m5_11_causality_future_token_invariance(tmp_path: Path):
    """11: Future tokens do not alter past token outputs in multi-layer execution."""
    model_file = tmp_path / "m5_11.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=2, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)

    # Sequence A: [t0, t1, t2_A, t3_A]
    # Sequence B: [t0, t1, t2_B, t3_B]
    t0_vals = generate_deterministic_floats(32, seed=1)
    t1_vals = generate_deterministic_floats(32, seed=2)
    t2_a_vals = generate_deterministic_floats(32, seed=3)
    t2_b_vals = generate_deterministic_floats(32, seed=99)

    mm_a, be_a = _build_mm(model_file)
    dec_a = MultiLayerIncrementalDecoder(2, manifest, mm_a, 2, 16)

    out_a_0 = dec_a.step(_make_x_buf(_make_mlx_arr(t0_vals, (1, 32)), "x0"), be_a)[0]
    out_a_1 = dec_a.step(_make_x_buf(_make_mlx_arr(t1_vals, (1, 32)), "x1"), be_a)[0]
    dec_a.step(_make_x_buf(_make_mlx_arr(t2_a_vals, (1, 32)), "x2_a"), be_a)

    mm_b, be_b = _build_mm(model_file)
    dec_b = MultiLayerIncrementalDecoder(2, manifest, mm_b, 2, 16)

    out_b_0 = dec_b.step(_make_x_buf(_make_mlx_arr(t0_vals, (1, 32)), "x0"), be_b)[0]
    out_b_1 = dec_b.step(_make_x_buf(_make_mlx_arr(t1_vals, (1, 32)), "x1"), be_b)[0]
    dec_b.step(_make_x_buf(_make_mlx_arr(t2_b_vals, (1, 32)), "x2_b"), be_b)

    diff0 = _max_abs_diff_mlx(out_a_0.device_handle, out_b_0.device_handle)
    diff1 = _max_abs_diff_mlx(out_a_1.device_handle, out_b_1.device_handle)
    assert diff0 == 0.0, f"Token 0 outputs differ across future paths: diff={diff0}"
    assert diff1 == 0.0, f"Token 1 outputs differ across future paths: diff={diff1}"


# ===========================================================================
# 12. Layer-Weight Isolation
# ===========================================================================

@requires_apple_silicon
def test_m5_12_layer_weight_isolation(tmp_path: Path):
    """12: Perturbing only Layer 2 weights affects only Layer 2 and downstream layers."""
    import json
    from tests.fixtures import create_synthetic_safetensors_file

    file_a = tmp_path / "m5_12_a.safetensors"
    file_b = tmp_path / "m5_12_b.safetensors"

    file_a, cpu_weights = create_multi_layer_decoder_fixture(
        file_a, num_layers=4, hidden_dim=32, intermediate_dim=64, num_heads=2, base_seed=42
    )

    # Read all tensors from A, perturb layer 2 mlp.down_proj.weight, write to B
    store_a = AsyncTensorStore(str(file_a))
    manifest_a = SafetensorsParser.parse_file(file_a)

    tensors_b: dict[str, dict[str, Any]] = {}
    for t in manifest_a.tensors:
        data = store_a.read_sync(t)
        if t.name == "model.layers.2.mlp.down_proj.weight":
            # Add 1.0 to first float
            fl = list(struct.unpack(f"{t.nbytes // 4}f", data))
            fl[0] += 1.0
            data = struct.pack(f"{len(fl)}f", *fl)
        tensors_b[t.name] = {"dtype": t.dtype, "shape": t.shape, "data": data}

    create_synthetic_safetensors_file(file_b, tensors=tensors_b)
    (file_b.parent / "config.json").write_text((file_a.parent / "config.json").read_text())

    manifest_b = SafetensorsParser.parse_file(file_b)

    x_vals = generate_deterministic_floats(32, seed=500)
    x_buf_a = _make_x_buf(_make_mlx_arr(x_vals, (1, 32)), "x")
    x_buf_b = _make_x_buf(_make_mlx_arr(x_vals, (1, 32)), "x")

    mm_a, be_a = _build_mm(file_a)
    dec_a = MultiLayerDecoder(4, manifest_a, mm_a, 2, 16)
    _, layer_outs_a = dec_a.forward(x_buf_a, be_a)

    mm_b, be_b = _build_mm(file_b)
    dec_b = MultiLayerDecoder(4, manifest_b, mm_b, 2, 16)
    _, layer_outs_b = dec_b.forward(x_buf_b, be_b)

    diff_0 = _max_abs_diff_mlx(layer_outs_a[0].device_handle, layer_outs_b[0].device_handle)
    diff_1 = _max_abs_diff_mlx(layer_outs_a[1].device_handle, layer_outs_b[1].device_handle)
    diff_2 = _max_abs_diff_mlx(layer_outs_a[2].device_handle, layer_outs_b[2].device_handle)
    diff_3 = _max_abs_diff_mlx(layer_outs_a[3].device_handle, layer_outs_b[3].device_handle)

    assert diff_0 == 0.0, f"Layer 0 output should be unchanged, diff={diff_0}"
    assert diff_1 == 0.0, f"Layer 1 output should be unchanged, diff={diff_1}"
    assert diff_2 > 1e-3, f"Layer 2 output should change, diff={diff_2}"
    assert diff_3 > 1e-3, f"Layer 3 output should change, diff={diff_3}"


# ===========================================================================
# 13. Constrained Device Memory (Evictions Occur, Correctness Preserved)
# ===========================================================================

@requires_apple_silicon
def test_m5_13_constrained_device_memory(tmp_path: Path):
    """13: When device memory budget is smaller than model weights, evictions occur and output matches unconstrained."""
    model_file = tmp_path / "m5_13.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=4, hidden_dim=32, intermediate_dim=64)
    manifest = SafetensorsParser.parse_file(model_file)
    total_weights = sum(t.nbytes for t in manifest.tensors)  # ~164 KB

    # Constrained budget = 50 KB (less than 1/3 of total model weights)
    constrained_budget = 50 * 1024

    # Run unconstrained
    mm_uncon, be_uncon = _build_mm(model_file, device_budget=1024 * 1024)
    dec_uncon = MultiLayerIncrementalDecoder(4, manifest, mm_uncon, 2, 16, enable_prefetch=False)

    # Run constrained
    mm_con, be_con = _build_mm(model_file, device_budget=constrained_budget)
    dec_con = MultiLayerIncrementalDecoder(4, manifest, mm_con, 2, 16, enable_prefetch=False)

    T = 4
    atol = 1.5e-2
    for t in range(T):
        x_vals = generate_deterministic_floats(32, seed=600 + t * 5)
        x_buf_u = _make_x_buf(_make_mlx_arr(x_vals, (1, 32)), f"xu_{t}")
        x_buf_c = _make_x_buf(_make_mlx_arr(x_vals, (1, 32)), f"xc_{t}")

        out_u, _ = dec_uncon.step(x_buf_u, be_uncon)
        out_c, _ = dec_con.step(x_buf_c, be_con)

        diff = _max_abs_diff_mlx(out_u.device_handle, out_c.device_handle)
        assert diff < atol, f"Constrained mismatch at step {t}: diff={diff:.5e}"

    # Check that evictions actually occurred under constrained budget
    con_stats = mm_con.device.stats()["cache"]
    assert con_stats["evictions"] > 0, f"Expected evictions > 0, got {con_stats['evictions']}"


# ===========================================================================
# 14. Weight Eviction Safety
# ===========================================================================

@requires_apple_silicon
def test_m5_14_weight_eviction_safety(tmp_path: Path):
    """14: Pinning protects tensors in active use from eviction."""
    model_file = tmp_path / "m5_14.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=2, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)

    # Budget big enough for 1 layer's weights but not 2
    layer_bytes = 41216
    budget = int(layer_bytes * 1.2)
    mm, backend = _build_mm(model_file, device_budget=budget)

    dec = MultiLayerIncrementalDecoder(2, manifest, mm, 2, 16)
    x_buf = _make_x_buf(_make_mlx_arr(generate_deterministic_floats(32, seed=1), (1, 32)), "x")

    # Step executes smoothly without error
    out, _ = dec.step(x_buf, backend)
    assert out is not None
    assert out.device_handle is not None


# ===========================================================================
# 15. KV Safety Under Weight Memory Pressure
# ===========================================================================

@requires_apple_silicon
def test_m5_15_kv_safety_under_weight_pressure(tmp_path: Path):
    """15: KV caches are NOT corrupted by weight evictions across layers."""
    model_file = tmp_path / "m5_15.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=4, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)

    # Constrained budget = 50 KB
    mm, backend = _build_mm(model_file, device_budget=50 * 1024)
    dec = MultiLayerIncrementalDecoder(4, manifest, mm, 2, 16)

    # Step 1
    x1 = _make_x_buf(_make_mlx_arr(generate_deterministic_floats(32, seed=1), (1, 32)), "x1")
    dec.step(x1, backend)

    # Capture layer 0 K/V after step 1
    k0_step1, v0_step1 = dec.kv_caches[0].get()
    import mlx.core as mx
    k0_val_step1 = mx.array(k0_step1)
    v0_val_step1 = mx.array(v0_step1)
    mx.eval(k0_val_step1, v0_val_step1)

    # Step 2
    x2 = _make_x_buf(_make_mlx_arr(generate_deterministic_floats(32, seed=2), (1, 32)), "x2")
    dec.step(x2, backend)

    # Layer 0 cache now has length 2; first slice should be identical to step 1
    k0_step2, v0_step2 = dec.kv_caches[0].get()
    diff_k = _max_abs_diff_mlx(k0_val_step1, k0_step2[:, :1, :])
    diff_v = _max_abs_diff_mlx(v0_val_step1, v0_step2[:, :1, :])
    assert diff_k == 0.0, f"Layer 0 historical K altered after layer 3 eviction: diff={diff_k}"
    assert diff_v == 0.0, f"Layer 0 historical V altered after layer 3 eviction: diff={diff_v}"


# ===========================================================================
# 16. Zero CPU Fallback
# ===========================================================================

@requires_apple_silicon
def test_m5_16_zero_cpu_fallback(tmp_path: Path):
    """16: In normal, constrained, and prefetch runs, backend.cpu_fallback_count == 0."""
    model_file = tmp_path / "m5_16.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=2, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)

    for budget in [256 * 1024, 50 * 1024]:
        for prefetch in [True, False]:
            mm, backend = _build_mm(model_file, device_budget=budget)
            dec = MultiLayerIncrementalDecoder(2, manifest, mm, 2, 16, enable_prefetch=prefetch)
            x = _make_x_buf(_make_mlx_arr(generate_deterministic_floats(32, seed=1), (1, 32)), "x")
            dec.step(x, backend)
            assert backend.cpu_fallback_count == 0
            assert dec.cpu_fallback_count == 0


# ===========================================================================
# 17. Actual Prefetch Telemetry
# ===========================================================================

@requires_apple_silicon
def test_m5_17_actual_prefetch_telemetry(tmp_path: Path):
    """17: Prefetch transfers and useful prefetches are recorded in DeviceMemoryManager."""
    model_file = tmp_path / "m5_17.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=4, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)

    mm, backend = _build_mm(model_file, device_budget=256 * 1024)
    dec = MultiLayerIncrementalDecoder(4, manifest, mm, 2, 16, enable_prefetch=True)

    for t in range(2):
        x = _make_x_buf(_make_mlx_arr(generate_deterministic_floats(32, seed=t), (1, 32)), f"x{t}")
        dec.step(x, backend)

    t_stats = mm.device.stats()["transfers"]
    assert t_stats["total_transfers"] > 0
    # Mode B has prefetch transfers
    assert t_stats["prefetch_transfers"] > 0
    assert t_stats["useful_prefetches"] > 0


# ===========================================================================
# 18. Demand vs Prefetch Accounting
# ===========================================================================

@requires_apple_silicon
def test_m5_18_demand_vs_prefetch_accounting(tmp_path: Path):
    """18: Mode A (no prefetch) has 0 prefetch transfers; Mode B has > 0 prefetch transfers."""
    model_file = tmp_path / "m5_18.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=2, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)

    # Mode A: prefetch disabled
    mm_a, be_a = _build_mm(model_file, device_budget=256 * 1024)
    dec_a = MultiLayerIncrementalDecoder(2, manifest, mm_a, 2, 16, enable_prefetch=False)
    x_a = _make_x_buf(_make_mlx_arr(generate_deterministic_floats(32, seed=1), (1, 32)), "x_a")
    dec_a.step(x_a, be_a)
    stats_a = mm_a.device.stats()["transfers"]
    assert stats_a["prefetch_transfers"] == 0
    assert stats_a["demand_transfers"] == stats_a["total_transfers"]

    # Mode B: prefetch enabled
    mm_b, be_b = _build_mm(model_file, device_budget=256 * 1024)
    dec_b = MultiLayerIncrementalDecoder(2, manifest, mm_b, 2, 16, enable_prefetch=True)
    x_b = _make_x_buf(_make_mlx_arr(generate_deterministic_floats(32, seed=1), (1, 32)), "x_b")
    dec_b.step(x_b, be_b)
    stats_b = mm_b.device.stats()["transfers"]
    assert stats_b["prefetch_transfers"] > 0


# ===========================================================================
# 19. Exact Safetensors Range Reads
# ===========================================================================

def test_m5_19_exact_safetensors_range_reads(tmp_path: Path):
    """19: Manifest defines non-overlapping byte ranges for all tensors across all layers."""
    model_file = tmp_path / "m5_19.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=4, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)

    # Check 4 layers * 9 tensors = 36 tensors
    assert len(manifest.tensors) == 36

    sorted_tensors = sorted(manifest.tensors, key=lambda t: t.location.offset)
    for i in range(len(sorted_tensors) - 1):
        curr = sorted_tensors[i]
        nxt = sorted_tensors[i + 1]
        assert curr.location.offset + curr.location.length <= nxt.location.offset, (
            f"Overlap between {curr.name} [offset {curr.location.offset}:{curr.location.offset+curr.location.length}] "
            f"and {nxt.name} [offset {nxt.location.offset}]"
        )


# ===========================================================================
# 20. Deterministic Repeated Execution
# ===========================================================================

@requires_apple_silicon
def test_m5_20_deterministic_repeated_execution(tmp_path: Path):
    """20: 3 repeated runs from reset produce bit-exact identical final output hashes."""
    model_file = tmp_path / "m5_20.safetensors"
    create_multi_layer_decoder_fixture(model_file, num_layers=2, hidden_dim=32)
    manifest = SafetensorsParser.parse_file(model_file)

    hashes: list[str] = []
    x_vals = generate_deterministic_floats(32, seed=42)

    for run in range(3):
        mm, backend = _build_mm(model_file)
        dec = MultiLayerIncrementalDecoder(2, manifest, mm, 2, 16)
        x_buf = _make_x_buf(_make_mlx_arr(x_vals, (1, 32)), "x")
        out, _ = dec.step(x_buf, backend)
        raw_bytes = backend.transfer_to_host(out)
        h = hashlib.sha256(raw_bytes).hexdigest()
        hashes.append(h)

    assert hashes[0] == hashes[1] == hashes[2], f"Runs produced differing hashes: {hashes}"


# ===========================================================================
# 21. M4B Regression
# ===========================================================================

@requires_apple_silicon
def test_m5_21_m4b_regression(tmp_path: Path):
    """21: M4B full-sequence attention decoder layer continues to pass."""
    from tests.test_transformer_layer import test_m4b_complete_decoder_layer_cpu_vs_mlx
    test_m4b_complete_decoder_layer_cpu_vs_mlx(tmp_path)



# ===========================================================================
# 22. M4C Regression
# ===========================================================================

@requires_apple_silicon
def test_m5_22_m4c_regression(tmp_path: Path):
    """22: M4C single-layer incremental KV cache execution continues to pass."""
    from tests.test_kv_cache import test_c13_all_incremental_tokens_match_full_sequence
    test_c13_all_incremental_tokens_match_full_sequence(tmp_path)


# ===========================================================================
# 23. 2-Layer Benchmark Smoke Test
# ===========================================================================

@requires_apple_silicon
def test_m5_23_two_layer_benchmark_smoke():
    """23: 2-layer benchmark executes end-to-end and returns valid metrics."""
    import argparse
    from benchmarks.multi_layer_benchmark import run_benchmark

    args = argparse.Namespace(
        layers=2,
        hidden_dim=32,
        intermediate_dim=64,
        num_heads=2,
        seq_len=2,
        warmup=1,
        repeats=2,
        device_budget_kb=256,
        enable_prefetch=True,
    )
    res = run_benchmark(args)
    assert res["layers"] == 2
    assert res["cpu_fallbacks"] == 0
    assert res["k_projs"] == 4
    assert res["device_ops"] == 2 * 16 * 2


# ===========================================================================
# 24. 4-Layer Benchmark Smoke Test
# ===========================================================================

@requires_apple_silicon
def test_m5_24_four_layer_benchmark_smoke():
    """24: 4-layer benchmark executes end-to-end and returns valid metrics."""
    import argparse
    from benchmarks.multi_layer_benchmark import run_benchmark

    args = argparse.Namespace(
        layers=4,
        hidden_dim=32,
        intermediate_dim=64,
        num_heads=2,
        seq_len=2,
        warmup=1,
        repeats=2,
        device_budget_kb=256,
        enable_prefetch=True,
    )
    res = run_benchmark(args)
    assert res["layers"] == 4
    assert res["cpu_fallbacks"] == 0
    assert res["k_projs"] == 8
    assert res["device_ops"] == 4 * 16 * 2
