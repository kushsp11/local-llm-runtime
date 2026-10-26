"""M16.5 — Tests for Llama 3.2 3B Execution-Aware Prefetch Engine and Dependency Planning."""
from __future__ import annotations

from pathlib import Path
import pytest
from llmrt.execution.causal_lm import CausalLM

LLAMA_PATH = Path("models/Llama-3.2-3B-Instruct")
requires_llama = pytest.mark.skipif(
    not LLAMA_PATH.exists(),
    reason="Requires Llama 3.2 3B model",
)


@requires_llama
def test_llama_prefetch_scheduling_under_memory_pressure():
    """Verify prefetch scheduling operates on Llama 3.2 3B multi-layer architecture."""
    # Run with 1.0 GB weight budget and prefetch enabled
    model = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=1024 * 1024 * 1024,
        ram_capacity_bytes=4 * 1024 * 1024 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
        enable_prefetch=True,
        prefetch_lookahead=2,
    )
    
    # Check that dependency planner and graph were built for 28 layers
    dec = model.multi_layer_decoder
    assert dec._graph is not None
    assert dec._plan is not None
    assert dec._dep_planner is not None
    assert dec.num_layers == 28
    
    # Run a short generate step
    prompt_tokens = [128000, 849, 21435, 3249]
    gen_ids = model.generate(prompt_tokens, max_new_tokens=2, add_bos=False)
    assert len(gen_ids) == 2
    
    # Check memory stats
    stats = model.memory_stats
    assert stats["weights_resident_bytes"] <= 1024 * 1024 * 1024
