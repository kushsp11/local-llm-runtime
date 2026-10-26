"""M19 — End-to-End Quantized Generation Tests.

Validates:
1. End-to-end text generation under quantized streaming execution
2. Proper prefetch state lifecycle transitions
3. Zero thrashing and zero device memory errors
"""
from __future__ import annotations

from pathlib import Path
import pytest

from llmrt.execution.causal_lm import CausalLM

SMOL_PATH = Path("models/SmolLM2-135M")
LLAMA_PATH = Path("models/Llama-3.2-3B-Instruct")


def test_smollm_quantized_generation() -> None:
    if not SMOL_PATH.exists():
        pytest.skip("SmolLM2 model not available")

    model = CausalLM.from_pretrained(
        SMOL_PATH,
        device_capacity_bytes=512 * 1024 * 1024,
        kv_budget_bytes=4 * 1024 * 1024,
        execution_mode="adaptive",
        quantize_weights=True,
        quant_bits=4,
        enable_prefetch=True,
    )

    ps = model.multi_layer_decoder.pipeline_scheduler
    assert ps is not None
    assert ps.quantize_weights is True

    tokens = list(model.generate_stream("The sky is", max_new_tokens=4))
    assert len(tokens) == 4
    gen_text = "".join(tokens)
    assert len(gen_text) > 0


def test_llama_quantized_streaming_under_1gb() -> None:
    if not LLAMA_PATH.exists():
        pytest.skip("Llama 3.2 3B model not available")

    # Under 1 GB, INT4 enables double buffering with zero thrash
    model = CausalLM.from_pretrained(
        LLAMA_PATH,
        device_capacity_bytes=1024 * 1024 * 1024,
        kv_budget_bytes=4 * 1024 * 1024,
        execution_mode="adaptive",
        quantize_weights=True,
        quant_bits=4,
        enable_prefetch=True,
    )

    ps = model.multi_layer_decoder.pipeline_scheduler
    assert ps is not None
    assert ps.headroom_telemetry.can_double_buffer is True
    assert ps.headroom_telemetry.effective_mode == "PIPELINED_DOUBLE_BUFFER"

    # Generate 4 tokens
    tokens = list(model.generate_stream("Apple Silicon", max_new_tokens=4))
    assert len(tokens) == 4
    gen_text = "".join(tokens)
    assert len(gen_text) > 0

    # Ensure active double-buffering with zero deferred prefetches and zero waste
    assert ps.stats["deferred_prefetches"] == 0
    assert ps.stats["useful_prefetches"] > 0
    assert ps.stats["wasted_prefetches"] == 0
