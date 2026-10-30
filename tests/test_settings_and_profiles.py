"""Focused tests for settings, named profiles persistence, and model settings application."""
from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Generator

import httpx
import pytest

from llmrt.server.app import LLMRTEngine, ServerConfig, create_server
from llmrt.server.settings import ModelSettings, SettingsManager, SettingsProfile


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MockEngineModel:
    def __init__(self, name: str = "mock-model") -> None:
        self.model_name = name

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        use_batched_prefill: bool = False,
        repetition_penalty: float = 1.0,
    ) -> Generator[str, None, None]:
        for token in ["Hello", " world", "!"]:
            yield token


def test_settings_manager_defaults_and_profiles():
    """Verify built-in profiles and default resolution."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = Path(tmpdir) / "settings.json"
        mgr = SettingsManager(config_path=cfg_path)

        assert mgr.active_profile_name == "default"
        assert "default" in mgr.profiles
        assert "low_memory" in mgr.profiles
        assert "performance" in mgr.profiles

        default_prof = mgr.get_active_profile()
        assert default_prof.defaults.budget_gb == 2.0
        assert default_prof.defaults.kv_budget_mb == 256.0
        assert default_prof.defaults.execution_mode == "adaptive"


def test_settings_persistence_across_restarts():
    """Verify changes to profiles and per-model settings persist when reloading from disk."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = Path(tmpdir) / "settings.json"
        mgr1 = SettingsManager(config_path=cfg_path)

        # 1. Create a custom profile
        mgr1.save_profile(
            "coding_profile",
            defaults={"budget_gb": 4.5, "kv_budget_mb": 512.0, "execution_mode": "pipelined", "speculative": True},
            description="Profile for fast code completion",
        )
        mgr1.set_active_profile("coding_profile")

        # 2. Add per-model settings
        mgr1.save_model_settings("SmolLM2-135M", {
            "budget_gb": 1.5,
            "quantize_weights": True,
            "quant_bits": 8,
            "repetition_penalty": 1.25,
        })

        # Verify in memory
        res1 = mgr1.resolve_settings_for_model("SmolLM2-135M")
        assert res1.budget_gb == 1.5
        assert res1.kv_budget_mb == 512.0  # Inherited from profile defaults
        assert res1.quantize_weights is True
        assert res1.quant_bits == 8
        assert res1.repetition_penalty == 1.25
        assert res1.execution_mode == "pipelined"

        # 3. Simulate server restart: create a new SettingsManager pointing to same file
        mgr2 = SettingsManager(config_path=cfg_path)
        assert mgr2.active_profile_name == "coding_profile"
        assert "coding_profile" in mgr2.profiles

        res2 = mgr2.resolve_settings_for_model("SmolLM2-135M")
        assert res2.budget_gb == 1.5
        assert res2.quantize_weights is True
        assert res2.quant_bits == 8
        assert res2.repetition_penalty == 1.25
        assert res2.execution_mode == "pipelined"


def test_per_model_settings_precedence():
    """Verify per-model settings strictly take precedence over profile defaults."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = Path(tmpdir) / "settings.json"
        mgr = SettingsManager(config_path=cfg_path)

        # Global profile defaults: budget_gb = 2.0
        assert mgr.get_active_profile().defaults.budget_gb == 2.0

        # Uncustomized model receives profile default
        res_uncustomized = mgr.resolve_settings_for_model("SomeOtherModel")
        assert res_uncustomized.budget_gb == 2.0
        assert res_uncustomized.quantize_weights is False

        # Customize a model
        mgr.save_model_settings("MySpecialModel", {
            "budget_gb": 6.0,
            "quantize_weights": True,
            "quant_bits": 4,
            "pin_model": True,
            "idle_ttl_minutes": 30,
        })

        # Lookup by exact name or path
        res_custom = mgr.resolve_settings_for_model("/models/MySpecialModel")
        assert res_custom.budget_gb == 6.0
        assert res_custom.quantize_weights is True
        assert res_custom.pin_model is True
        assert res_custom.idle_ttl_minutes == 30
        assert res_custom.kv_budget_mb == 256.0  # fell back to profile default


def test_protected_profile_deletion():
    """Verify built-in profiles cannot be deleted."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = Path(tmpdir) / "settings.json"
        mgr = SettingsManager(config_path=cfg_path)
        with pytest.raises(ValueError, match="Cannot delete protected profile"):
            mgr.delete_profile("default")


@pytest.fixture
def settings_server():
    """Spins up server with an isolated SettingsManager."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = Path(tmpdir) / "settings.json"
        settings_mgr = SettingsManager(config_path=cfg_path)

        port = get_free_port()
        cfg = ServerConfig(
            host="127.0.0.1",
            port=port,
            model_path="mock-app-model",
            device_capacity_bytes=2 * 1024 * 1024 * 1024,
            kv_budget_bytes=256 * 1024 * 1024,
            lazy_load=False,
        )
        mock = MockEngineModel("mock-app-model")
        engine = LLMRTEngine(cfg, model=mock, settings_manager=settings_mgr)
        server = create_server(cfg, engine=engine, settings_manager=settings_mgr)

        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        time.sleep(0.1)

        base_url = f"http://127.0.0.1:{port}"
        yield base_url, engine, settings_mgr
        server.shutdown()
        server.server_close()


def test_api_settings_endpoints(settings_server):
    """Verify GET and POST /api/settings and profile management REST endpoints."""
    base_url, engine, mgr = settings_server
    with httpx.Client(base_url=base_url) as client:
        # 1. GET /api/settings
        res = client.get("/api/settings")
        assert res.status_code == 200
        data = res.json()
        assert data["active_profile"] == "default"
        assert len(data["profiles"]) >= 3
        assert "resolved_settings" in data
        assert "live_engine_config" in data
        assert data["live_engine_config"]["budget_gb"] == 2.0

        # 2. POST /api/profiles/save
        save_res = client.post("/api/profiles/save", json={
            "name": "workstation",
            "description": "High memory developer preset",
            "defaults": {
                "budget_gb": 12.0,
                "kv_budget_mb": 1024.0,
                "execution_mode": "pipelined",
                "speculative": True,
                "speculative_k": 8,
            }
        })
        assert save_res.status_code == 200
        assert save_res.json()["status"] == "ok"

        # 3. POST /api/profiles/switch
        switch_res = client.post("/api/profiles/switch", json={"name": "workstation"})
        assert switch_res.status_code == 200
        assert switch_res.json()["active_profile"] == "workstation"
        assert switch_res.json()["resolved_settings"]["budget_gb"] == 12.0
        assert switch_res.json()["resolved_settings"]["speculative_k"] == 8

        # 4. POST /api/settings (save per-model settings)
        mod_res = client.post("/api/settings", json={
            "model": "SmolLM2-135M",
            "settings": {
                "budget_gb": 1.0,
                "quantize_weights": True,
                "quant_bits": 4,
            }
        })
        assert mod_res.status_code == 200
        assert mod_res.json()["status"] == "ok"

        # 5. Verify /api/settings reflects the updated profile and model overrides
        check_res = client.get("/api/settings")
        assert check_res.status_code == 200
        c_data = check_res.json()
        assert c_data["active_profile"] == "workstation"
        assert "SmolLM2-135M" in c_data["per_model_settings"]
        assert c_data["per_model_settings"]["SmolLM2-135M"]["budget_gb"] == 1.0


def test_model_load_applies_all_per_model_settings(settings_server):
    """Verify POST /api/models/load applies device budget, KV budget, mode, quantization, speculative, pinning, and TTL to engine."""
    base_url, engine, mgr = settings_server

    # Monkeypatch switch_model to test API dispatch and settings propagation
    def fake_switch(new_cfg):
        engine.config = new_cfg
        engine.model_name = new_cfg.model_path
        engine.model = MockEngineModel(new_cfg.model_path)
    engine.switch_model = fake_switch

    # Create dummy model folder for load test
    with tempfile.TemporaryDirectory() as tmp_model_dir:
        p = Path(tmp_model_dir) / "test_model"
        p.mkdir()
        (p / "model.safetensors").touch()
        (p / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))

        with httpx.Client(base_url=base_url) as client:
            load_payload = {
                "model_path": str(p),
                "budget_gb": 3.5,
                "kv_budget_mb": 512.0,
                "mode": "pipelined",
                "quantize_weights": True,
                "quant_bits": 8,
                "quant_group_size": 128,
                "speculative": True,
                "speculative_k": 6,
                "repetition_penalty": 1.30,
                "pin_model": True,
                "idle_ttl_minutes": 45,
                "save_settings": True,
            }

            res = client.post("/api/models/load", json=load_payload)
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "ok"
            assert data["budget_gb"] == 3.5
            assert data["kv_budget_mb"] == 512.0
            assert data["execution_mode"] == "pipelined"
            assert data["quantize_weights"] is True
            assert data["quant_bits"] == 8
            assert data["quant_group_size"] == 128
            assert data["speculative"] is True
            assert data["speculative_k"] == 6
            assert data["repetition_penalty"] == 1.30
            assert data["pin_model"] is True
            assert data["idle_ttl_minutes"] == 45

            # Verify engine.config actually has these values applied
            assert engine.config.device_capacity_bytes == int(3.5 * 1024 * 1024 * 1024)
            assert engine.config.kv_budget_bytes == int(512.0 * 1024 * 1024)
            assert engine.config.execution_mode == "pipelined"
            assert engine.config.quantize_weights is True
            assert engine.config.quant_bits == 8
            assert engine.config.quant_group_size == 128
            assert engine.config.speculative is True
            assert engine.config.speculative_k == 6
            assert engine.config.repetition_penalty == 1.30
            assert engine.pin_model is True
            assert engine.idle_ttl_minutes == 45

            # Verify /api/models returns these applied settings
            models_res = client.get("/api/models")
            cur = models_res.json()["current_model"]
            assert cur["budget_gb"] == 3.5
            assert cur["kv_budget_mb"] == 512.0
            assert cur["mode"] == "pipelined"
            assert cur["quantize_weights"] is True
            assert cur["quant_bits"] == 8
            assert cur["speculative"] is True
            assert cur["speculative_k"] == 6
            assert cur["repetition_penalty"] == 1.30
            assert cur["pin_model"] is True
            assert cur["idle_ttl_minutes"] == 45

            # Verify /api/telemetry returns these applied settings
            telem_res = client.get("/api/telemetry")
            t_data = telem_res.json()
            assert t_data["budget_gb"] == 3.5
            assert t_data["mode"] == "pipelined"
            assert t_data["quantize_weights"] is True
            assert t_data["speculative"] is True
            assert t_data["pin_model"] is True
            assert t_data["idle_ttl_minutes"] == 45
