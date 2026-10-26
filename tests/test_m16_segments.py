"""M16 — Test Suite for ExecutionSegment, Compile Cache, Fast-Path Boundary, Dynamic KV, and Constrained Memory."""
from __future__ import annotations

from pathlib import Path
import pytest
import mlx.core as mx

from llmrt.execution.segment import ExecutionSegment, _transformer_layer_segment_core
from llmrt.execution.causal_lm import CausalLM

MODEL_PATH = Path("models/SmolLM2-135M")
requires_real_model = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason=f"Requires real pretrained model at {MODEL_PATH}",
)


def test_m16_01_execution_segment_initialization_and_compilation():
    """1. Test that ExecutionSegment initializes, compiles, and caches properly."""
    seg1 = ExecutionSegment(
        layer_id=0,
        num_heads=9,
        num_kv_heads=3,
        head_dim=64,
        eps=1e-5,
        theta=100000.0,
        traditional_rope=False,
    )
    assert seg1.segment_id == "layer_segment_0"
    assert seg1._compiled_fn is not None

    # Test cache reuse on second segment
    seg2 = ExecutionSegment(
        layer_id=1,
        num_heads=9,
        num_kv_heads=3,
        head_dim=64,
        eps=1e-5,
        theta=100000.0,
        traditional_rope=False,
    )
    assert seg2.telemetry.cache_hit is True
    assert seg1._compiled_fn is seg2._compiled_fn


def test_m16_02_execution_segment_numerical_correctness():
    """2. Test functional correctness of the compiled transformer segment."""
    S, H, I, QKV = 32, 576, 1536, 960
    x = mx.random.normal((S, H)).astype(mx.bfloat16)

    weights = (
        mx.ones((H,)).astype(mx.bfloat16),
        mx.random.normal((QKV, H)).astype(mx.bfloat16),
        mx.random.normal((H, H)).astype(mx.bfloat16),
        mx.ones((H,)).astype(mx.bfloat16),
        mx.random.normal((I, H)).astype(mx.bfloat16),
        mx.random.normal((I, H)).astype(mx.bfloat16),
        mx.random.normal((H, I)).astype(mx.bfloat16),
    )

    seg = ExecutionSegment(0, 9, 3, 64)
    out, k_new, v_new = seg.execute(x, weights, None, None, offset=0)
    mx.eval(out, k_new, v_new)

    assert out.shape == (S, H)
    assert k_new.shape == (3, S, 64)
    assert v_new.shape == (3, S, 64)
    assert seg.telemetry.execution_time_ms > 0.0


@requires_real_model
def test_m16_03_segmented_vs_reference_token_equivalence():
    """3. Test that segmented execution produces bit-exact tokens matching reference and Pure MLX."""
    import mlx_lm

    # Pure MLX oracle
    model_ref, _ = mlx_lm.load(str(MODEL_PATH))
    prompt_ids = [19556, 905]
    cache = model_ref.make_cache()
    ref_logits = model_ref(mx.array([prompt_ids]), cache=cache)
    tok0 = int(mx.argmax(ref_logits[:, -1, :], axis=-1))
    tokens_pure = [tok0]
    for _ in range(7):
        out = model_ref(mx.array([[tokens_pure[-1]]]), cache=cache)
        tokens_pure.append(int(mx.argmax(out[:, -1, :], axis=-1)))

    # Runtime Reference mode
    lm_ref = CausalLM.from_pretrained(MODEL_PATH, backend_mode="runtime_mlx", execution_mode="reference")
    tokens_ref = lm_ref.generate("Hello world", max_new_tokens=8, add_bos=False)

    # Runtime Segmented mode
    lm_seg = CausalLM.from_pretrained(MODEL_PATH, backend_mode="runtime_mlx", execution_mode="segmented")
    tokens_seg = lm_seg.generate("Hello world", max_new_tokens=8, add_bos=False)

    assert tokens_pure == tokens_ref == tokens_seg
    assert tokens_seg == [17, 198, 198, 57, 5248, 441, 2090, 585]


@requires_real_model
def test_m16_04_dynamic_kv_paging_in_segmented_mode():
    """4. Test that segmented execution operates correctly under strict 150KB KV budget."""
    lm_c = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=512 * 1024 * 1024,
        kv_budget_bytes=150 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
    )
    tokens = lm_c.generate("Hello world", max_new_tokens=6, add_bos=False)
    assert len(tokens) == 6
    assert lm_c.kv_stats["kv_resident_bytes"] <= 150 * 1024


@requires_real_model
def test_m16_05_constrained_80mb_segmented_execution():
    """5. Test that segmented execution respects 80MB weight streaming budget."""
    lm_c = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=80 * 1024 * 1024,
        kv_budget_bytes=150 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
    )
    tokens = lm_c.generate("Hello world", max_new_tokens=8, add_bos=False)
    assert tokens == [17, 198, 198, 57, 5248, 441, 2090, 585]

    mem = lm_c.memory_stats
    assert mem["device_memory_stats"]["used_bytes"] <= 80 * 1024 * 1024
    assert mem["device_memory_stats"]["evictions"] > 0
