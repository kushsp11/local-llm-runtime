"""M21 — Regression Safety Tests for Speculative Decoding."""
from __future__ import annotations

import sys
from unittest.mock import patch
import pytest

from llmrt.execution.speculative import SpeculativeConfig, PromptLookupDrafter
from llmrt.cli.main import main


def test_speculative_config_defaults() -> None:
    cfg = SpeculativeConfig()
    assert cfg.draft_k == 4
    assert cfg.mode == "prompt_lookup"
    assert cfg.ngram_min == 1
    assert cfg.ngram_max == 4


def test_cli_speculative_flags(capsys: pytest.CaptureFixture[str]) -> None:
    test_args = [
        "llmrt",
        "generate",
        "--model",
        "models/SmolLM2-135M",
        "--prompt",
        "The planets revolve around the sun",
        "--max-tokens",
        "4",
        "--budget-gb",
        "0.5",
        "--speculative",
        "--speculative-k",
        "2",
    ]
    with patch.object(sys, "argv", test_args):
        main()
    out = capsys.readouterr().out
    assert "Output" in out
    assert "Generated 4 tokens" in out
