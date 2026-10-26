"""M16.5 — Tests for Llama 3.2 3B End-to-End Correctness and Token Agreement."""
from __future__ import annotations

import json
from pathlib import Path
import pytest
from llmrt.execution.causal_lm import CausalLM

LLAMA_PATH = Path("models/Llama-3.2-3B-Instruct")
REF_PATH = Path("benchmarks/data/m165_pure_mlx_reference.json")

requires_llama = pytest.mark.skipif(
    not (LLAMA_PATH.exists() and REF_PATH.exists()),
    reason="Requires Llama 3.2 3B model and reference data",
)


@requires_llama
def test_llama_reference_mode_correctness():
    """Verify Reference execution mode matches Pure MLX tokens exactly."""
    with open(REF_PATH) as f:
        ref = json.load(f)
    prompt_tokens = ref["prompt_tokens"]
    ref_tokens = ref["generated_tokens"]

    model = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=8 * 1024**3,
        backend_mode="runtime_mlx",
        execution_mode="reference",
    )
    gen_ids = model.generate(prompt_tokens, max_new_tokens=8, add_bos=False)
    assert gen_ids == ref_tokens


@requires_llama
def test_llama_segmented_mode_correctness():
    """Verify Segmented execution mode matches Pure MLX tokens exactly."""
    with open(REF_PATH) as f:
        ref = json.load(f)
    prompt_tokens = ref["prompt_tokens"]
    ref_tokens = ref["generated_tokens"]

    model = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=8 * 1024**3,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
    )
    gen_ids = model.generate(prompt_tokens, max_new_tokens=8, add_bos=False)
    assert gen_ids == ref_tokens
