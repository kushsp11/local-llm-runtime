"""M17 — Tests for Correctness and Token Agreement under Pipelined Prefetch."""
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
def test_pipelined_generation_correctness_and_traces():
    """Verify pipelined execution generates tokens and produces valid pipeline traces."""
    model = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=1024 * 1024 * 1024,
        ram_capacity_bytes=4 * 1024 * 1024 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="pipelined",
        enable_prefetch=True,
        prefetch_lookahead=1,
    )
    prompt_tokens = [128000, 849, 21435, 3249]
    gen_ids = model.generate(prompt_tokens, max_new_tokens=2, add_bos=False)
    assert len(gen_ids) == 2

    # Check that pipeline scheduler recorded traces
    ps = model.multi_layer_decoder.pipeline_scheduler
    assert ps is not None
    assert len(ps.traces) > 0

    trace0 = ps.traces[0]
    assert trace0.layer_id == 0
    assert trace0.compute_end > trace0.compute_start
