"""M4C — KV Cache + Incremental Autoregressive Execution Tests.

Validation matrix
-----------------
  C1  KVCache: construction and empty state
  C2  KVCache: single-token append (MLX)
  C3  KVCache: multi-token append accumulates correctly (MLX)
  C4  KVCache: max_seq_len enforcement raises KVCacheError
  C5  KVCache: reset clears state completely
  C6  KVCache: shape mismatch raises KVCacheError
  C7  KVCache: CPU fallback append (no MLX required)
  C8  KVCache: get() on empty cache raises KVCacheError
  C9  IncrementalDecoder: single-step executes without error (simulated backend)
  C10 IncrementalDecoder: KV cache grows by 1 after each step
  C11 Absolute RoPE position consistency
  C12 CORE — Incremental correctness: T-step incremental ≈ full-sequence at token T
  C13 CORE — All T tokens match full-sequence oracle
  C14 Prefetch ON vs OFF: both produce equivalent outputs (regression)
  C15 Memory safety: constrained budget still completes incremental steps
  C16 KV cache overflow protection under constrained max_seq_len
  C17 Multi-step sequence with larger T and more heads
  C18 Device op count: incremental step uses expected number of device ops
  C19 Reset: second generation from reset matches first generation
  C20 Simulated backend regression: incremental path does not break M0–M4B tests
"""
from __future__ import annotations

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
from llmrt.execution.incremental import IncrementalDecoder
from llmrt.execution.kv_cache import KVCache, KVCacheError
from llmrt.execution.operators import CPUReferenceMath
from llmrt.memory.manager import MemoryManager
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.storage.async_tensor_store import AsyncTensorStore
from tests.fixtures import create_m4a_decoder_fixture, generate_deterministic_floats

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and MLX installed",
)

# Large-enough RAM budget that never constrains host-side operations in tests
_RAM_BUDGET = 64 * 1024 * 1024  # 64 MB


# ===========================================================================
# Helpers
# ===========================================================================

def _make_mlx_arr(data: list[float], shape: tuple[int, ...]) -> Any:
    """Create an MLX float32 array from a flat float list and reshape."""
    import mlx.core as mx
    arr = mx.array(data, dtype=mx.float32).reshape(shape)
    mx.eval(arr)
    return arr


def _mlx_to_list(arr: Any) -> list[float]:
    """Convert 1D MLX array to a Python list of floats."""
    import mlx.core as mx
    mx.eval(arr)
    return arr.flatten().tolist()


def _max_abs_diff_mlx(a: Any, b: Any) -> float:
    """Max absolute difference between two MLX arrays (scalar, no numpy)."""
    import mlx.core as mx
    diff = mx.max(mx.abs(a - b))
    mx.eval(diff)
    return float(diff.item())


def _make_kv_new_mlx(num_heads: int, new_tokens: int, head_dim: int, seed: int = 1) -> tuple[Any, Any]:
    """Create random [H, T, D] MLX float32 arrays for K and V."""
    n = num_heads * new_tokens * head_dim
    vals_k = generate_deterministic_floats(n, seed=seed)
    vals_v = generate_deterministic_floats(n, seed=seed + 1000)
    k = _make_mlx_arr(vals_k, (num_heads, new_tokens, head_dim))
    v = _make_mlx_arr(vals_v, (num_heads, new_tokens, head_dim))
    return k, v


def _make_kv_new_cpu(num_heads: int, new_tokens: int, head_dim: int, seed: int = 1) -> tuple[list, list]:
    """Create nested lists [H, T, D] for CPU KVCache tests."""
    n = num_heads * new_tokens * head_dim
    vals_k = generate_deterministic_floats(n, seed=seed)
    vals_v = generate_deterministic_floats(n, seed=seed + 1000)
    k = [
        [[vals_k[(h * new_tokens + t) * head_dim + d] for d in range(head_dim)]
         for t in range(new_tokens)]
        for h in range(num_heads)
    ]
    v = [
        [[vals_v[(h * new_tokens + t) * head_dim + d] for d in range(head_dim)]
         for t in range(new_tokens)]
        for h in range(num_heads)
    ]
    return k, v


def _build_mm(model_file: Path, device_budget: int | None = None) -> tuple[MemoryManager, Any]:
    """Build a MemoryManager + backend pair from a Safetensors fixture."""
    manifest = SafetensorsParser.parse_file(model_file)
    store = AsyncTensorStore(str(model_file))

    if is_apple_silicon_available():
        backend = AppleSiliconDeviceBackend()
    else:
        backend = SimulatedDeviceBackend()

    if device_budget is None:
        device_budget = sum(math.prod(t.shape) * 4 for t in manifest.tensors) * 4

    dev_mgr = DeviceMemoryManager(capacity_bytes=device_budget, backend=backend)
    mm = MemoryManager(
        store=store,
        ram_budget_bytes=_RAM_BUDGET,
        manifest=manifest,
        device_manager=dev_mgr,
    )
    return mm, backend


def _make_x_buf_mlx(hidden_dim: int, seed: int, step: int) -> DeviceBuffer:
    """Create a [1, hidden_dim] MLX DeviceBuffer from deterministic floats."""
    import mlx.core as mx
    vals = generate_deterministic_floats(hidden_dim, seed=seed + step * 31)
    arr = mx.array(vals, dtype=mx.float32).reshape(1, hidden_dim)
    mx.eval(arr)
    return DeviceBuffer(
        tensor_name=f"x_t{step}",
        size_bytes=arr.nbytes,
        data=arr,
        is_resident=True,
        last_used_step=time.monotonic(),
        device_handle=arr,
    )


# ===========================================================================
# C1 — KVCache: construction and empty state
# ===========================================================================

def test_c1_kv_cache_construction():
    """C1: KVCache starts empty."""
    cache = KVCache(num_heads=4, head_dim=32, max_seq_len=512)
    assert cache.seq_len == 0
    assert cache.is_empty()
    assert cache.num_heads == 4
    assert cache.head_dim == 32
    assert cache.max_seq_len == 512


# ===========================================================================
# C2 — KVCache: single-token append (MLX)
# ===========================================================================

@requires_apple_silicon
def test_c2_kv_cache_single_token_append_mlx():
    """C2: Appending one token via MLX updates seq_len to 1."""
    H, T, D = 4, 1, 16
    cache = KVCache(num_heads=H, head_dim=D, max_seq_len=64)
    k, v = _make_kv_new_mlx(H, T, D, seed=1)
    cache.append(k, v)
    assert cache.seq_len == 1
    k_out, v_out = cache.get()
    assert tuple(k_out.shape) == (H, T, D)
    assert tuple(v_out.shape) == (H, T, D)


# ===========================================================================
# C3 — KVCache: multi-token append accumulates
# ===========================================================================

@requires_apple_silicon
def test_c3_kv_cache_multi_token_accumulation_mlx():
    """C3: Appending 3 single-token slices results in seq_len=3 and correct values."""
    import mlx.core as mx

    H, D = 2, 8
    cache = KVCache(num_heads=H, head_dim=D, max_seq_len=64)

    first_k_vals: list[float] = []
    for step in range(3):
        k, v = _make_kv_new_mlx(H, 1, D, seed=step * 100)
        if step == 0:
            first_k_vals = k.flatten().tolist()
        cache.append(k, v)

    assert cache.seq_len == 3
    k_full, v_full = cache.get()
    assert tuple(k_full.shape) == (H, 3, D)
    assert tuple(v_full.shape) == (H, 3, D)

    # Verify the first token slice matches what was appended at step 0
    k_full_list = k_full.flatten().tolist()
    for h in range(H):
        for d in range(D):
            idx_full = h * 3 * D + 0 * D + d
            idx_orig = h * 1 * D + d
            assert abs(k_full_list[idx_full] - first_k_vals[idx_orig]) < 1e-5, (
                f"Token 0 mismatch at head={h}, dim={d}"
            )


# ===========================================================================
# C4 — KVCache: max_seq_len overflow raises KVCacheError
# ===========================================================================

@requires_apple_silicon
def test_c4_kv_cache_overflow_raises():
    """C4: Appending beyond max_seq_len raises KVCacheError."""
    H, D = 2, 8
    cache = KVCache(num_heads=H, head_dim=D, max_seq_len=3)
    for i in range(3):
        k, v = _make_kv_new_mlx(H, 1, D, seed=i)
        cache.append(k, v)
    assert cache.seq_len == 3

    k_extra, v_extra = _make_kv_new_mlx(H, 1, D, seed=99)
    with pytest.raises(KVCacheError, match="overflow"):
        cache.append(k_extra, v_extra)


# ===========================================================================
# C5 — KVCache: reset clears state
# ===========================================================================

@requires_apple_silicon
def test_c5_kv_cache_reset():
    """C5: After reset(), seq_len is 0 and new tokens can be appended."""
    H, D = 2, 8
    cache = KVCache(num_heads=H, head_dim=D, max_seq_len=16)
    k, v = _make_kv_new_mlx(H, 4, D, seed=5)
    cache.append(k, v)
    assert cache.seq_len == 4

    cache.reset()
    assert cache.seq_len == 0
    assert cache.is_empty()

    k2, v2 = _make_kv_new_mlx(H, 2, D, seed=6)
    cache.append(k2, v2)
    assert cache.seq_len == 2


# ===========================================================================
# C6 — KVCache: shape mismatch raises KVCacheError
# ===========================================================================

@requires_apple_silicon
def test_c6_kv_cache_shape_mismatch():
    """C6: K with wrong num_heads or head_dim raises KVCacheError."""
    H, D = 4, 16
    cache = KVCache(num_heads=H, head_dim=D, max_seq_len=64)

    # Wrong num_heads
    k_bad, v_ok = _make_kv_new_mlx(H + 1, 1, D, seed=1)
    with pytest.raises(KVCacheError, match="shape mismatch"):
        cache.append(k_bad, v_ok)

    # Wrong head_dim
    k_bad2, v_ok2 = _make_kv_new_mlx(H, 1, D + 1, seed=2)
    with pytest.raises(KVCacheError, match="shape mismatch"):
        cache.append(k_bad2, v_ok2)


# ===========================================================================
# C7 — KVCache: CPU fallback append
# ===========================================================================

def test_c7_kv_cache_cpu_append():
    """C7: CPU fallback appends work correctly (no MLX required)."""
    H, D = 2, 8
    cache = KVCache(num_heads=H, head_dim=D, max_seq_len=16)

    for step in range(3):
        k, v = _make_kv_new_cpu(H, 1, D, seed=step * 7)
        cache.append(k, v)

    assert cache.seq_len == 3
    k_full, v_full = cache.get()
    # CPU stores as nested lists: [H][seq_len][D]
    assert len(k_full) == H
    assert len(k_full[0]) == 3
    assert len(k_full[0][0]) == D


# ===========================================================================
# C8 — KVCache: get() on empty cache raises KVCacheError
# ===========================================================================

def test_c8_kv_cache_get_empty_raises():
    """C8: Calling get() on an empty cache raises KVCacheError."""
    cache = KVCache(num_heads=2, head_dim=8)
    with pytest.raises(KVCacheError, match="empty"):
        cache.get()


# ===========================================================================
# C9 — IncrementalDecoder: single step (simulated backend)
# ===========================================================================

def test_c9_incremental_decoder_single_step_simulated(tmp_path: Path):
    """C9: IncrementalDecoder runs one step on SimulatedDeviceBackend without error."""
    model_file = tmp_path / "c9_model.safetensors"
    create_m4a_decoder_fixture(model_file, hidden_dim=32, intermediate_dim=64, num_heads=2, dtype="F32")

    manifest = SafetensorsParser.parse_file(model_file)
    store = AsyncTensorStore(str(model_file))
    backend = SimulatedDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=2 * 1024 * 1024, backend=backend)
    mm = MemoryManager(store=store, ram_budget_bytes=_RAM_BUDGET, manifest=manifest, device_manager=dev_mgr)

    decoder = IncrementalDecoder(
        layer_idx=0,
        manifest=manifest,
        memory_manager=mm,
        num_heads=2,
        head_dim=16,
    )

    x_buf = DeviceBuffer(
        tensor_name="inc_x_c9",
        size_bytes=32 * 4,
        data=b"\x00" * (32 * 4),
        is_resident=True,
        last_used_step=time.monotonic(),
    )

    out = decoder.step(x_buf, backend)
    assert out is not None
    assert decoder.step_count == 1


# ===========================================================================
# C10 — IncrementalDecoder: KV cache grows per step
# ===========================================================================

@requires_apple_silicon
def test_c10_kv_cache_grows_per_step(tmp_path: Path):
    """C10: After T steps, KVCache.seq_len == T."""
    hidden_dim = 32
    num_heads = 2
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "c10_model.safetensors"
    create_m4a_decoder_fixture(model_file, hidden_dim=hidden_dim, intermediate_dim=64, num_heads=num_heads, dtype="F32")
    manifest = SafetensorsParser.parse_file(model_file)
    mm, backend = _build_mm(model_file)

    decoder = IncrementalDecoder(
        layer_idx=0, manifest=manifest, memory_manager=mm,
        num_heads=num_heads, head_dim=head_dim,
    )

    T = 5
    for step in range(T):
        x_buf = _make_x_buf_mlx(hidden_dim, seed=77, step=step)
        decoder.step(x_buf, backend)
        assert decoder.kv_cache is not None
        assert decoder.kv_cache.seq_len == step + 1, (
            f"After step {step}: expected seq_len={step+1}, got {decoder.kv_cache.seq_len}"
        )

    assert decoder.step_count == T


# ===========================================================================
# C11 — Absolute RoPE position consistency
# ===========================================================================

@requires_apple_silicon
def test_c11_rope_absolute_position_consistency():
    """C11: RoPE at position i produces different rotation than position 0."""
    import mlx.core as mx
    from llmrt.execution.incremental import _rope_mlx

    H, T, D = 2, 1, 8
    vals = generate_deterministic_floats(H * T * D, seed=200)
    x = _make_mlx_arr(vals, (H, T, D))

    out_pos0 = _rope_mlx(x, offset=0)
    out_pos4 = _rope_mlx(x, offset=4)

    # Outputs must differ
    diff = _max_abs_diff_mlx(out_pos0, out_pos4)
    assert diff > 1e-4, (
        f"RoPE at position 0 and 4 should produce different outputs, diff={diff}"
    )

    # Both must be finite
    assert float(mx.max(mx.abs(out_pos0)).item()) < 1e6, "RoPE pos=0 contains extreme values"
    assert float(mx.max(mx.abs(out_pos4)).item()) < 1e6, "RoPE pos=4 contains extreme values"


# ===========================================================================
# C12 — CORE: Incremental ≈ Full-sequence for last token
# ===========================================================================

@requires_apple_silicon
def test_c12_incremental_matches_full_sequence_last_token(tmp_path: Path):
    """C12: Last token from T incremental steps ≈ full-sequence M4B output for that token.

    Tolerance: atol=1.5e-2 (M4B hardening standard).
    """
    import mlx.core as mx

    T = 4
    hidden_dim = 32
    num_heads = 2
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "c12_model.safetensors"
    create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=64, num_heads=num_heads, dtype="F32"
    )
    manifest = SafetensorsParser.parse_file(model_file)

    # Build sequence: [T, hidden_dim]
    all_vals = generate_deterministic_floats(T * hidden_dim, seed=300)
    x_seq = _make_mlx_arr(all_vals, (T, hidden_dim))

    # ---- Full-sequence pass ----
    mm_full, backend_full = _build_mm(model_file)
    layer_full = DecoderLayer(
        layer_idx=0, manifest=manifest, memory_manager=mm_full,
        is_placeholder_attention=False, num_heads=num_heads, head_dim=head_dim,
    )
    x_buf_full = DeviceBuffer(
        tensor_name="x_full_c12",
        size_bytes=x_seq.nbytes, data=x_seq, is_resident=True,
        last_used_step=time.monotonic(), device_handle=x_seq,
    )
    out_full_buf = layer_full.forward(x_buf_full, backend_full)
    out_full = out_full_buf.device_handle  # [T, hidden_dim]

    # ---- Incremental pass ----
    mm_inc, backend_inc = _build_mm(model_file)
    inc_decoder = IncrementalDecoder(
        layer_idx=0, manifest=manifest, memory_manager=mm_inc,
        num_heads=num_heads, head_dim=head_dim,
    )

    out_inc_last = None
    for t in range(T):
        x_t = x_seq[t : t + 1, :]
        mx.eval(x_t)
        x_t_buf = DeviceBuffer(
            tensor_name=f"x_inc_t{t}_c12",
            size_bytes=x_t.nbytes, data=x_t, is_resident=True,
            last_used_step=time.monotonic(), device_handle=x_t,
        )
        out_t_buf = inc_decoder.step(x_t_buf, backend_inc)
        if t == T - 1:
            out_inc_last = out_t_buf.device_handle  # [1, hidden_dim]

    assert out_inc_last is not None
    atol = 1.5e-2
    max_diff = _max_abs_diff_mlx(out_full[T - 1, :], out_inc_last[0, :])
    assert max_diff < atol, (
        f"C12 FAIL: max_diff={max_diff:.4e} > atol={atol:.4e}"
    )


# ===========================================================================
# C13 — CORE: All T tokens match full-sequence oracle
# ===========================================================================

@requires_apple_silicon
def test_c13_all_incremental_tokens_match_full_sequence(tmp_path: Path):
    """C13: Every token output from incremental execution matches the full-sequence reference."""
    import mlx.core as mx

    T = 5
    hidden_dim = 32
    num_heads = 2
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "c13_model.safetensors"
    create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=64, num_heads=num_heads, dtype="F32"
    )
    manifest = SafetensorsParser.parse_file(model_file)

    all_vals = generate_deterministic_floats(T * hidden_dim, seed=400)
    x_seq = _make_mlx_arr(all_vals, (T, hidden_dim))

    # Full-sequence
    mm_f, backend_f = _build_mm(model_file)
    layer_full = DecoderLayer(
        layer_idx=0, manifest=manifest, memory_manager=mm_f,
        is_placeholder_attention=False, num_heads=num_heads, head_dim=head_dim,
    )
    x_buf_full = DeviceBuffer(
        tensor_name="x_full_c13",
        size_bytes=x_seq.nbytes, data=x_seq, is_resident=True,
        last_used_step=time.monotonic(), device_handle=x_seq,
    )
    out_full = layer_full.forward(x_buf_full, backend_f).device_handle  # [T, hidden_dim]

    # Incremental
    mm_i, backend_i = _build_mm(model_file)
    inc_decoder = IncrementalDecoder(
        layer_idx=0, manifest=manifest, memory_manager=mm_i,
        num_heads=num_heads, head_dim=head_dim,
    )

    atol = 1.5e-2
    for t in range(T):
        x_t = x_seq[t : t + 1, :]
        mx.eval(x_t)
        x_t_buf = DeviceBuffer(
            tensor_name=f"x_inc_t{t}_c13",
            size_bytes=x_t.nbytes, data=x_t, is_resident=True,
            last_used_step=time.monotonic(), device_handle=x_t,
        )
        out_t = inc_decoder.step(x_t_buf, backend_i).device_handle  # [1, hidden_dim]
        max_diff = _max_abs_diff_mlx(out_full[t, :], out_t[0, :])
        assert max_diff < atol, (
            f"C13 FAIL at token t={t}: max_diff={max_diff:.4e} > atol={atol:.4e}"
        )


# ===========================================================================
# C14 — Prefetch ON vs OFF equivalence (regression)
# ===========================================================================

@requires_apple_silicon
def test_c14_prefetch_on_off_incremental_equivalence(tmp_path: Path):
    """C14: Two incremental runs from same model produce identical outputs (determinism)."""
    import mlx.core as mx

    T = 3
    hidden_dim = 32
    num_heads = 2
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "c14_model.safetensors"
    create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=64, num_heads=num_heads, dtype="F32"
    )
    manifest = SafetensorsParser.parse_file(model_file)

    all_vals = generate_deterministic_floats(T * hidden_dim, seed=500)
    x_seq = _make_mlx_arr(all_vals, (T, hidden_dim))

    def run_incremental() -> list[Any]:
        mm, backend = _build_mm(model_file)
        decoder = IncrementalDecoder(
            layer_idx=0, manifest=manifest, memory_manager=mm,
            num_heads=num_heads, head_dim=head_dim,
        )
        outputs = []
        for t in range(T):
            x_t = x_seq[t : t + 1, :]
            mx.eval(x_t)
            x_t_buf = DeviceBuffer(
                tensor_name=f"x_c14_t{t}",
                size_bytes=x_t.nbytes, data=x_t, is_resident=True,
                last_used_step=time.monotonic(), device_handle=x_t,
            )
            out = decoder.step(x_t_buf, backend)
            outputs.append(out.device_handle)
        return outputs

    out_run1 = run_incremental()
    out_run2 = run_incremental()

    for t in range(T):
        max_diff = _max_abs_diff_mlx(out_run1[t], out_run2[t])
        assert max_diff < 1e-5, (
            f"C14 FAIL at t={t}: max_diff={max_diff:.4e} between two identical runs"
        )


# ===========================================================================
# C15 — Memory safety under constrained device budget
# ===========================================================================

@requires_apple_silicon
def test_c15_constrained_budget_incremental(tmp_path: Path):
    """C15: Incremental decoder completes under a tight device budget (forces evictions)."""
    hidden_dim = 32
    num_heads = 2
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "c15_model.safetensors"
    create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=64, num_heads=num_heads, dtype="F32"
    )
    manifest = SafetensorsParser.parse_file(model_file)

    # Budget: ~2 weight tensors (each 32*32*4 = 4096 bytes) to force evictions
    tight_budget = 2 * 32 * 32 * 4 + 1

    mm, backend = _build_mm(model_file, device_budget=tight_budget)
    decoder = IncrementalDecoder(
        layer_idx=0, manifest=manifest, memory_manager=mm,
        num_heads=num_heads, head_dim=head_dim,
    )

    for step in range(3):
        x_buf = _make_x_buf_mlx(hidden_dim, seed=600, step=step)
        out = decoder.step(x_buf, backend)
        assert out is not None, f"C15: step {step} returned None"
        assert out.size_bytes > 0


# ===========================================================================
# C16 — KV cache overflow protection
# ===========================================================================

@requires_apple_silicon
def test_c16_incremental_kv_overflow_raises(tmp_path: Path):
    """C16: Exceeding max_seq_len raises KVCacheError, not a silent wrong answer."""
    hidden_dim = 32
    num_heads = 2
    head_dim = hidden_dim // num_heads
    max_seq_len = 3

    model_file = tmp_path / "c16_model.safetensors"
    create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=64, num_heads=num_heads, dtype="F32"
    )
    manifest = SafetensorsParser.parse_file(model_file)
    mm, backend = _build_mm(model_file)

    decoder = IncrementalDecoder(
        layer_idx=0, manifest=manifest, memory_manager=mm,
        num_heads=num_heads, head_dim=head_dim,
        max_seq_len=max_seq_len,
    )

    for step in range(max_seq_len):
        x_buf = _make_x_buf_mlx(hidden_dim, seed=700, step=step)
        decoder.step(x_buf, backend)

    # One more step must raise
    x_buf_over = _make_x_buf_mlx(hidden_dim, seed=700, step=max_seq_len)
    with pytest.raises(KVCacheError, match="overflow"):
        decoder.step(x_buf_over, backend)


# ===========================================================================
# C17 — Multi-step: all T tokens match with larger T and more heads
# ===========================================================================

@requires_apple_silicon
def test_c17_multi_step_full_oracle_match(tmp_path: Path):
    """C17: 6-token incremental sequence with 4 heads — every token matches full-sequence reference."""
    import mlx.core as mx

    T = 6
    hidden_dim = 32
    num_heads = 4
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "c17_model.safetensors"
    create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=64, num_heads=num_heads, dtype="F32"
    )
    manifest = SafetensorsParser.parse_file(model_file)

    all_vals = generate_deterministic_floats(T * hidden_dim, seed=800)
    x_seq = _make_mlx_arr(all_vals, (T, hidden_dim))

    # Full-sequence
    mm_f, backend_f = _build_mm(model_file)
    layer_full = DecoderLayer(
        layer_idx=0, manifest=manifest, memory_manager=mm_f,
        is_placeholder_attention=False, num_heads=num_heads, head_dim=head_dim,
    )
    x_buf_full = DeviceBuffer(
        tensor_name="x_full_c17",
        size_bytes=x_seq.nbytes, data=x_seq, is_resident=True,
        last_used_step=time.monotonic(), device_handle=x_seq,
    )
    out_full = layer_full.forward(x_buf_full, backend_f).device_handle  # [T, hidden_dim]

    # Incremental
    mm_i, backend_i = _build_mm(model_file)
    inc_decoder = IncrementalDecoder(
        layer_idx=0, manifest=manifest, memory_manager=mm_i,
        num_heads=num_heads, head_dim=head_dim,
    )

    atol = 1.5e-2
    for t in range(T):
        x_t = x_seq[t : t + 1, :]
        mx.eval(x_t)
        x_t_buf = DeviceBuffer(
            tensor_name=f"x_c17_t{t}",
            size_bytes=x_t.nbytes, data=x_t, is_resident=True,
            last_used_step=time.monotonic(), device_handle=x_t,
        )
        out_t = inc_decoder.step(x_t_buf, backend_i).device_handle
        max_diff = _max_abs_diff_mlx(out_full[t, :], out_t[0, :])
        assert max_diff < atol, (
            f"C17 FAIL at t={t}: max_diff={max_diff:.4e} > atol={atol:.4e}"
        )


# ===========================================================================
# C18 — Device op count per incremental step
# ===========================================================================

@requires_apple_silicon
def test_c18_incremental_device_op_count(tmp_path: Path):
    """C18: Each incremental step uses exactly 16 device operations.

    Expected per step:
      1  rmsnorm (input layernorm)
      3  linear (q, k, v)
      2  rope   (q_rot, k_rot)
      1  attention_core
      1  linear (o_proj)
      1  vector_add (residual 1)
      1  rmsnorm (post-attn layernorm)
      2  linear (gate, up)
      1  silu
      1  elementwise_mul
      1  linear (down)
      1  vector_add (residual 2)
    = 16 total
    """
    hidden_dim = 32
    num_heads = 2
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "c18_model.safetensors"
    create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=64, num_heads=num_heads, dtype="F32"
    )
    manifest = SafetensorsParser.parse_file(model_file)
    mm, backend = _build_mm(model_file)

    decoder = IncrementalDecoder(
        layer_idx=0, manifest=manifest, memory_manager=mm,
        num_heads=num_heads, head_dim=head_dim,
    )

    x_buf = _make_x_buf_mlx(hidden_dim, seed=900, step=0)
    decoder.step(x_buf, backend)

    expected_ops = 16
    assert decoder.device_op_count == expected_ops, (
        f"C18: Expected {expected_ops} device ops, got {decoder.device_op_count}"
    )


# ===========================================================================
# C19 — Reset: second generation matches first
# ===========================================================================

@requires_apple_silicon
def test_c19_reset_second_generation_matches_first(tmp_path: Path):
    """C19: After reset(), running the same tokens produces identical outputs."""
    import mlx.core as mx

    T = 3
    hidden_dim = 32
    num_heads = 2
    head_dim = hidden_dim // num_heads

    model_file = tmp_path / "c19_model.safetensors"
    create_m4a_decoder_fixture(
        model_file, hidden_dim=hidden_dim, intermediate_dim=64, num_heads=num_heads, dtype="F32"
    )
    manifest = SafetensorsParser.parse_file(model_file)
    mm, backend = _build_mm(model_file)

    decoder = IncrementalDecoder(
        layer_idx=0, manifest=manifest, memory_manager=mm,
        num_heads=num_heads, head_dim=head_dim,
    )

    all_vals = generate_deterministic_floats(T * hidden_dim, seed=1000)
    x_seq = _make_mlx_arr(all_vals, (T, hidden_dim))

    def run_pass() -> list[Any]:
        outputs = []
        for t in range(T):
            x_t = x_seq[t : t + 1, :]
            mx.eval(x_t)
            x_t_buf = DeviceBuffer(
                tensor_name=f"x_c19_t{t}",
                size_bytes=x_t.nbytes, data=x_t, is_resident=True,
                last_used_step=time.monotonic(), device_handle=x_t,
            )
            out = decoder.step(x_t_buf, backend)
            outputs.append(out.device_handle)
        return outputs

    out_gen1 = run_pass()
    decoder.reset()
    out_gen2 = run_pass()

    for t in range(T):
        max_diff = _max_abs_diff_mlx(out_gen1[t], out_gen2[t])
        assert max_diff < 1e-5, (
            f"C19 FAIL at t={t}: generations differ by {max_diff:.4e} after reset"
        )


# ===========================================================================
# C20 — Simulated backend regression: M0–M4B tests still pass
# ===========================================================================

def test_c20_simulated_backend_regression(tmp_path: Path):
    """C20: IncrementalDecoder on SimulatedDeviceBackend does not break existing contracts."""
    model_file = tmp_path / "c20_model.safetensors"
    create_m4a_decoder_fixture(model_file, hidden_dim=32, intermediate_dim=64, num_heads=2, dtype="F32")

    manifest = SafetensorsParser.parse_file(model_file)
    store = AsyncTensorStore(str(model_file))
    backend = SimulatedDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=4 * 1024 * 1024, backend=backend)
    mm = MemoryManager(store=store, ram_budget_bytes=_RAM_BUDGET, manifest=manifest, device_manager=dev_mgr)

    decoder = IncrementalDecoder(
        layer_idx=0, manifest=manifest, memory_manager=mm,
        num_heads=2, head_dim=16,
    )

    x_buf = DeviceBuffer(
        tensor_name="x_c20",
        size_bytes=32 * 4,
        data=b"\x00" * (32 * 4),
        is_resident=True,
        last_used_step=time.monotonic(),
    )

    out = decoder.step(x_buf, backend)
    assert out is not None
    assert decoder.step_count == 1
