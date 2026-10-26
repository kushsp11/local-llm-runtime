"""M16.5 — Tests for Llama 3.2 3B Memory Pressure and Residency Management."""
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
def test_llama_constrained_weight_budget():
    """Verify execution under strict 1.0 GB device weight budget."""
    with open(REF_PATH) as f:
        ref = json.load(f)
    prompt_tokens = ref["prompt_tokens"]
    ref_tokens = ref["generated_tokens"]

    model = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=1024 * 1024**2,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
        enable_prefetch=True,
    )

    gen_ids = model.generate(prompt_tokens, max_new_tokens=4, add_bos=False)
    assert gen_ids == ref_tokens[:4]

    m_stats = model.memory_stats
    dev_stats = m_stats.get("device_memory_stats", {})
    assert dev_stats.get("peak_bytes", 0) <= 1024 * 1024**2


@requires_llama
def test_llama_dual_pressure_execution():
    """Verify simultaneous weight budget and KV cache budget enforcement."""
    with open(REF_PATH) as f:
        ref = json.load(f)
    prompt_tokens = ref["prompt_tokens"]
    ref_tokens = ref["generated_tokens"]

    model = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=1024 * 1024**2,
        kv_budget_bytes=1024 * 1024,
        backend_mode="runtime_mlx",
        execution_mode="segmented",
        enable_prefetch=True,
    )

    gen_ids = model.generate(prompt_tokens, max_new_tokens=4, add_bos=False)
    assert gen_ids == ref_tokens[:4]
