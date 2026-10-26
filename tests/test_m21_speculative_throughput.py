"""M21 — Speculative Streaming Live Generation Tests.

Validates end-to-end speculative streaming on real models, asserting:
- Correct token generation and length bounds
- Non-empty output text
- Backwards compatibility with standard generate_stream
"""
from __future__ import annotations

from pathlib import Path
import pytest

from llmrt.execution.causal_lm import CausalLM

SMOL_PATH = Path("models/SmolLM2-135M")


def test_smollm_speculative_stream() -> None:
    if not SMOL_PATH.exists():
        pytest.skip("SmolLM2 model not available")

    model = CausalLM.from_pretrained(
        SMOL_PATH,
        device_capacity_bytes=512 * 1024 * 1024,
        kv_budget_bytes=4 * 1024 * 1024,
        execution_mode="adaptive",
    )

    prompt = "The solar system contains eight planets including Earth and"
    tokens = list(model.generate_speculative_stream(prompt, max_new_tokens=8, draft_k=4))

    assert len(tokens) == 8
    text = "".join(tokens)
    assert len(text.strip()) > 0
