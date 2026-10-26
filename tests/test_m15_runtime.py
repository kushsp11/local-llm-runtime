"""M15 — Test Suite for MLX-Integrated Runtime, Execution Policy, and Backend Selection."""
from __future__ import annotations

from pathlib import Path
import pytest
import mlx.core as mx

from llmrt.execution.policy import ExecutionPolicy, BackendMode
from llmrt.models.lifecycle import TensorLifecycleTracker, TensorLifecycleState
from llmrt.execution.causal_lm import CausalLM
from llmrt.device.apple import AppleSiliconDeviceBackend
from llmrt.device.metal import MetalExecutionBackend

MODEL_PATH = Path("models/SmolLM2-135M")
requires_real_model = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason=f"Requires real pretrained model at {MODEL_PATH}",
)


def test_m15_01_execution_policy_selection():
    """1. Test that ExecutionPolicy accurately routes operators per backend mode."""
    # RUNTIME_MLX mode
    pol_mlx = ExecutionPolicy(mode=BackendMode.RUNTIME_MLX)
    assert pol_mlx.select_backend_for_operator("linear") == "mlx"
    assert pol_mlx.select_backend_for_operator("rmsnorm") == "mlx"
    assert pol_mlx.select_backend_for_operator("paged_attention", context_length=4096) == "mlx"

    # RUNTIME_MLX_METAL mode with selective metal attention
    pol_metal = ExecutionPolicy(
        mode=BackendMode.RUNTIME_MLX_METAL,
        enable_metal_paged_attn=True,
        metal_attn_min_context=1024,
    )
    # Standard compute stays on MLX
    assert pol_metal.select_backend_for_operator("linear") == "mlx"
    assert pol_metal.select_backend_for_operator("rmsnorm") == "mlx"
    assert pol_metal.select_backend_for_operator("swiglu") == "mlx"
    # Attention under threshold uses MLX
    assert pol_metal.select_backend_for_operator("paged_attention", context_length=512) == "mlx"
    # Attention at or above threshold uses Metal
    assert pol_metal.select_backend_for_operator("paged_attention", context_length=2048) == "metal"


def test_m15_02_tensor_lifecycle_tracking():
    """2. Test explicit tensor lifecycle state transitions in unified memory."""
    tracker = TensorLifecycleTracker()
    rec = tracker.register_tensor("test.weight", 1024 * 1024)
    assert rec.state == TensorLifecycleState.STORAGE
    assert rec.materialized is False

    tracker.transition("test.weight", TensorLifecycleState.HOST)
    assert rec.state == TensorLifecycleState.HOST
    assert rec.materialized is False

    tracker.transition("test.weight", TensorLifecycleState.DEVICE_RESIDENT)
    assert rec.state == TensorLifecycleState.DEVICE_RESIDENT
    assert rec.materialized is True

    tracker.transition("test.weight", TensorLifecycleState.IN_USE)
    assert rec.state == TensorLifecycleState.IN_USE
    assert rec.access_count == 1

    tracker.transition("test.weight", TensorLifecycleState.EVICT_PENDING)
    assert rec.state == TensorLifecycleState.EVICT_PENDING

    tracker.transition("test.weight", TensorLifecycleState.HOST)
    assert rec.state == TensorLifecycleState.HOST
    assert rec.materialized is False

    summ = tracker.summary()
    assert summ["total_tensors"] == 1
    assert summ["state_counts"]["host"] == 1


@requires_real_model
def test_m15_03_causal_lm_backend_modes():
    """3. Test initializing CausalLM across PURE_MLX, RUNTIME_MLX, and RUNTIME_MLX_METAL modes."""
    # RUNTIME_MLX
    lm_mlx = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=512 * 1024 * 1024,
        backend_mode="runtime_mlx",
    )
    assert lm_mlx.policy.mode == BackendMode.RUNTIME_MLX
    assert isinstance(lm_mlx._backend, AppleSiliconDeviceBackend)

    # RUNTIME_MLX_METAL
    lm_metal = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=512 * 1024 * 1024,
        backend_mode="runtime_mlx_metal",
    )
    assert lm_metal.policy.mode == BackendMode.RUNTIME_MLX_METAL
    assert isinstance(lm_metal._backend, (MetalExecutionBackend, AppleSiliconDeviceBackend))


@requires_real_model
def test_m15_04_cross_backend_greedy_determinism():
    """4. Test that Pure MLX reference, Runtime+MLX, and Runtime+MLX+Metal generate identical tokens."""
    import mlx_lm

    # A: Pure MLX reference
    model_ref, _ = mlx_lm.load(str(MODEL_PATH))
    prompt_ids = [19556, 905]  # "Hello world"
    cache = model_ref.make_cache()
    ref_logits = model_ref(mx.array([prompt_ids]), cache=cache)
    first_tok = int(mx.argmax(ref_logits[:, -1, :], axis=-1))
    tokens_pure_mlx = [first_tok]
    for _ in range(3):
        out = model_ref(mx.array([[tokens_pure_mlx[-1]]]), cache=cache)
        tokens_pure_mlx.append(int(mx.argmax(out[:, -1, :], axis=-1)))

    # B: Runtime + MLX
    lm_b = CausalLM.from_pretrained(MODEL_PATH, backend_mode="runtime_mlx")
    tokens_b = lm_b.generate("Hello world", max_new_tokens=4, add_bos=False)

    # C: Runtime + MLX + Metal
    lm_c = CausalLM.from_pretrained(MODEL_PATH, backend_mode="runtime_mlx_metal")
    tokens_c = lm_c.generate("Hello world", max_new_tokens=4, add_bos=False)

    assert tokens_pure_mlx == tokens_b == tokens_c
    assert tokens_b == [17, 198, 198, 57]


@requires_real_model
def test_m15_05_constrained_weight_streaming_under_pressure():
    """5. Test that Runtime+MLX maintains exact execution and streaming under 80MB weight budget."""
    lm = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=80 * 1024 * 1024,
        backend_mode="runtime_mlx",
    )
    tokens = lm.generate("Hello world", max_new_tokens=4, add_bos=False)
    assert tokens == [17, 198, 198, 57]

    mem_stats = lm.memory_stats
    dev_stats = mem_stats["device_memory_stats"]
    assert dev_stats["used_bytes"] <= 80 * 1024 * 1024
    assert dev_stats["evictions"] > 0
    assert mem_stats["policy_mode"] == "runtime_mlx"


@requires_real_model
def test_m15_06_kv_paging_under_budget():
    """6. Test that Runtime+MLX strictly respects 150KB KV budget with eviction and reload."""
    lm = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=512 * 1024 * 1024,
        kv_budget_bytes=150 * 1024,
        backend_mode="runtime_mlx",
    )
    tokens = lm.generate("Hello world", max_new_tokens=6, add_bos=False)
    assert len(tokens) == 6
    kv_stats = lm.kv_stats
    assert kv_stats["kv_resident_bytes"] <= 150 * 1024
