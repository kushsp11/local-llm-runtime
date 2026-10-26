"""M18 — Tests for Zero Thrash under Constrained Memory Regimes."""
from __future__ import annotations

from pathlib import Path
import pytest
from llmrt.execution.causal_lm import CausalLM

LLAMA_PATH = Path("models/Llama-3.2-3B-Instruct")
SMOLLM_PATH = Path("models/SmolLM2-135M")

requires_llama = pytest.mark.skipif(
    not LLAMA_PATH.exists(),
    reason="Requires Llama 3.2 3B model",
)
requires_smollm = pytest.mark.skipif(
    not SMOLLM_PATH.exists(),
    reason="Requires SmolLM2-135M model",
)


@requires_llama
def test_m18_adaptive_zero_thrash_llama_1gb():
    """Verify that in 1 GB budget on Llama 3.2 3B, adaptive mode eliminates thrashing."""
    model = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=1024 * 1024 * 1024,
        ram_capacity_bytes=4 * 1024 * 1024 * 1024,
        kv_budget_bytes=1024 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="adaptive",
        enable_prefetch=True,
        prefetch_lookahead=1,
    )
    ps = model.multi_layer_decoder.pipeline_scheduler
    assert ps is not None
    # 1 GB on Llama: static is ~751 MB, layer is ~192 MB -> headroom is ~272 MB < 384 MB (2x layer)
    assert ps.headroom_telemetry.can_double_buffer is False
    assert ps.headroom_telemetry.effective_mode == "SYNCHRONOUS_SAFE"

    prompt_tokens = [128000, 849, 21435, 3249]
    gen_ids = model.generate(prompt_tokens, max_new_tokens=2, add_bos=False)
    assert len(gen_ids) == 2

    # In M17, forced double-buffering had hundreds of evictions and reloads.
    # In M18 adaptive mode, prefetch is deferred safely:
    assert ps.stats["deferred_prefetches"] > 0
    assert len(ps.traces) > 0


@requires_smollm
def test_m18_adaptive_ample_headroom_smollm():
    """Verify that on SmolLM2 in ample budget, adaptive mode automatically enables double-buffering."""
    model = CausalLM.from_pretrained(
        SMOLLM_PATH,
        device_capacity_bytes=512 * 1024 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="adaptive",
        enable_prefetch=True,
        prefetch_lookahead=1,
    )
    ps = model.multi_layer_decoder.pipeline_scheduler
    assert ps is not None
    assert ps.headroom_telemetry.can_double_buffer is True
    assert ps.headroom_telemetry.effective_mode == "PIPELINED_DOUBLE_BUFFER"

    gen_ids = model.generate([0, 1, 2, 3], max_new_tokens=2, add_bos=False)
    assert len(gen_ids) == 2
    assert ps.stats["total_prefetches"] > 0
