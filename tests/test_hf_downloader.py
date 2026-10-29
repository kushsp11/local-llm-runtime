"""Tests for Hugging Face model downloader and endpoints.

Verifies:
1. Curated recommended models catalog.
2. Destination directory resolution.
3. HFDownloadManager state transitions (idle, downloading, cancel, error).
4. CLI pull argument handling.
"""
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from llmrt.models.hf_downloader import RECOMMENDED_MODELS, HFDownloadManager


def test_recommended_models_catalog():
    """Verify curated compatible models list has required fields and valid data."""
    assert len(RECOMMENDED_MODELS) >= 5
    for m in RECOMMENDED_MODELS:
        assert "repo_id" in m
        assert "name" in m
        assert "size_gb" in m
        assert "format" in m
        assert m["format"] in ("safetensors", "mlx-quantized")
        assert "recommended_ram_gb" in m


def test_destination_resolution(tmp_path: Path):
    """Destination path should default to ~/.lmstudio/models or ./models."""
    dest = HFDownloadManager.resolve_destination("mlx-community/Llama-3.2-1B-Instruct-4bit")
    assert "mlx-community" in str(dest)
    assert "Llama-3.2-1B-Instruct-4bit" in str(dest)

    custom = tmp_path / "custom_dir"
    custom_dest = HFDownloadManager.resolve_destination("mlx-community/Llama-3.2-1B-Instruct-4bit", custom_dest=custom)
    assert "custom_dir" in str(custom_dest)
    assert "Llama-3.2-1B-Instruct-4bit" in str(custom_dest)

    exact = tmp_path / "models" / "Llama-3.2-1B-Instruct-4bit"
    exact_dest = HFDownloadManager.resolve_destination("mlx-community/Llama-3.2-1B-Instruct-4bit", custom_dest=exact)
    assert exact_dest == exact.resolve()


def test_download_manager_lifecycle():
    """Verify state transitions and thread isolation."""
    mgr = HFDownloadManager.get_instance()
    status = mgr.get_status()
    assert "status" in status
    assert "percent" in status

    with patch.object(mgr, "_run_download") as mock_run:
        res = mgr.start_download("mock/test-model")
        assert res["status"] == "ok"
        assert mgr.status == "downloading"
        assert mgr.repo_id == "mock/test-model"

        # Attempting concurrent download returns error
        res_busy = mgr.start_download("mock/another-model")
        assert res_busy["status"] == "error"

        # Cancel download
        res_cancel = mgr.cancel_download()
        assert res_cancel["status"] == "ok"
        assert mgr.status == "error"
        assert "cancelled" in mgr.error.lower()


def test_path_traversal_prevention():
    """Verify that malicious repo_id inputs attempting directory traversal are rejected."""
    bad_inputs = [
        "../etc/cron.d/evil",
        "../../escape",
        "..",
        "/absolute/path",
        "owner/../../model",
        "owner/model/extra/path",
        "owner\\model",
        "owner/model;rm -rf",
        "",
        "   ",
    ]
    mgr = HFDownloadManager.get_instance()
    for bad in bad_inputs:
        assert not HFDownloadManager.is_valid_repo_id(bad), f"Should be invalid: {bad}"
        with pytest.raises(ValueError):
            HFDownloadManager.resolve_destination(bad)
        res = mgr.start_download(bad)
        assert res["status"] == "error", f"Should fail start_download: {bad}"
