"""Tests for CLI entrypoint and interactive streaming generation."""
from __future__ import annotations

import io
import sys
from unittest.mock import patch, MagicMock
import pytest

from llmrt.cli.main import main


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(sys, "argv", ["llmrt", "version"]):
        main()
    out = capsys.readouterr().out
    assert "llmrt version" in out


def test_cli_device_info(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(sys, "argv", ["llmrt", "device-info"]):
        main()
    out = capsys.readouterr().out
    assert "Apple Silicon Device" in out
    assert "Architecture:" in out


def test_cli_generate_smol(capsys: pytest.CaptureFixture[str]) -> None:
    test_args = [
        "llmrt",
        "generate",
        "--model",
        "models/SmolLM2-135M",
        "--prompt",
        "Hello",
        "--max-tokens",
        "2",
        "--budget-gb",
        "0.5",
    ]
    with patch.object(sys, "argv", test_args):
        main()
    out = capsys.readouterr().out
    assert "Loading model from models/SmolLM2-135M" in out
    assert "Scheduling Telemetry:" in out
    assert "Output" in out
    assert "Generated 2 tokens" in out
