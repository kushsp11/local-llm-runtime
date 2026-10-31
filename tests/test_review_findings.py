import json
import socket
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from llmrt.models.safetensors_parser import SafetensorsParser, SafetensorsParseError
from llmrt.server.app import LLMRTEngine, ServerConfig, create_server
from llmrt.server.tool_calls import normalize_tools, parse_tool_output, validate_tool_arguments
from llmrt.execution.mlx_adapter import MLXModelAdapter


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


class MockModel:
    def __init__(self, name: str = "mock-model"):
        self.name = name
        self.closed = False

    def close(self):
        self.closed = True

    def generate(self, prompt, **kwargs):
        return [1, 2, 3]

    def generate_stream(self, prompt, **kwargs):
        yield "Hello"

    @property
    def memory_stats(self):
        return {
            "kv_resident_bytes": 1024 * 1024 * 8,
            "kv_pending_evict_bytes": 0,
        }

    @property
    def kv_stats(self):
        return {
            "kv_resident_bytes": 1024 * 1024 * 8,
            "kv_budget_bytes": 1024 * 1024 * 64,
            "kv_tokens_cached": 16,
        }


def test_get_routes_require_api_key_when_configured():
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="mock-model",
        api_key="secret-api-key",
    )
    mock_model = MockModel("mock-model")
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url) as client:
            # 1. Unauthenticated GET to API routes must return 401
            for route in ("/v1/models", "/api/models", "/api/settings", "/api/telemetry"):
                res = client.get(route)
                assert res.status_code == 401, f"Expected 401 on unauthenticated GET {route}, got {res.status_code}"
                assert "Authorization" in res.json().get("error", {}).get("message", "")

            # 2. Authenticated GET with Bearer token must succeed (200)
            headers = {"Authorization": "Bearer secret-api-key"}
            for route in ("/v1/models", "/api/models", "/api/settings", "/api/telemetry"):
                res = client.get(route, headers=headers)
                assert res.status_code == 200, f"Expected 200 on authenticated GET {route}, got {res.status_code}"

            # 3. /health remains open for health probes
            res_health = client.get("/health")
            assert res_health.status_code == 200
            assert res_health.json()["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()


def test_safetensors_missing_indexed_shard(tmp_path):
    from tests.fixtures import create_synthetic_safetensors_file

    # Create directory with index.json specifying 2 shards, but only create 1 shard
    index_data = {
        "metadata": {"format": "pt"},
        "weight_map": {
            "model.embed.weight": "shard-1.safetensors",
            "model.layer.0.weight": "shard-2.safetensors",
        },
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index_data))

    # Write only shard-1
    create_synthetic_safetensors_file(
        tmp_path / "shard-1.safetensors",
        tensors={"model.embed.weight": {"dtype": "F32", "shape": [4, 4]}},
    )

    # parse_directory must fail because shard-2 is missing
    with pytest.raises(FileNotFoundError) as exc_info:
        SafetensorsParser.parse_directory(tmp_path)
    assert "missing indexed shard" in str(exc_info.value).lower()


def test_safetensors_missing_indexed_tensor(tmp_path):
    from tests.fixtures import create_synthetic_safetensors_file

    # Create directory with index specifying a tensor that isn't actually in the shard
    index_data = {
        "metadata": {"format": "pt"},
        "weight_map": {
            "model.embed.weight": "shard-1.safetensors",
            "model.missing.weight": "shard-1.safetensors",
        },
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index_data))

    create_synthetic_safetensors_file(
        tmp_path / "shard-1.safetensors",
        tensors={"model.embed.weight": {"dtype": "F32", "shape": [4, 4]}},
    )

    with pytest.raises(SafetensorsParseError) as exc_info:
        SafetensorsParser.parse_directory(tmp_path)
    assert "missing in parsed shards" in str(exc_info.value).lower()


def test_failed_model_switch_preserves_active_model_and_settings(tmp_path):
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="initial-model",
    )
    initial_model = MockModel("initial-model")
    engine = LLMRTEngine(cfg, model=initial_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url) as client:
            # Save valid initial settings
            client.post("/api/models/load", json={"model_path": "initial-model", "budget_gb": 4.0})

            # Attempt to switch to an invalid/non-existent model
            res = client.post("/api/models/load", json={"model_path": "/nonexistent/invalid_path", "budget_gb": 99.0})
            assert res.status_code == 400 or res.status_code == 500

            # Verify initial model is STILL active and NOT closed
            assert engine.model is initial_model
            assert initial_model.closed is False
            assert engine.model_name == "initial-model"

            # Verify settings for nonexistent model were NOT persisted
            data = engine.settings_manager.to_dict()
            assert "/nonexistent/invalid_path" not in data.get("model_settings", {})
    finally:
        server.shutdown()
        server.server_close()


def test_unbounded_and_non_dict_request_body_rejected():
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="mock-model",
    )
    mock_model = MockModel("mock-model")
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url) as client:
            # 1. Non-dict JSON (array) -> 400
            res_arr = client.post(
                "/v1/chat/completions",
                content=json.dumps([{"role": "user", "content": "hi"}]).encode(),
                headers={"Content-Type": "application/json"},
            )
            assert res_arr.status_code == 400
            assert "JSON object" in res_arr.json()["error"]["message"]

            # 2. Non-dict JSON (string) -> 400
            res_str = client.post(
                "/v1/chat/completions",
                content=b'"just a string"',
                headers={"Content-Type": "application/json"},
            )
            assert res_str.status_code == 400
            assert "JSON object" in res_str.json()["error"]["message"]

            # 3. Excessive Content-Length -> 413
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.connect(("127.0.0.1", port))
                req = (
                    b"POST /v1/chat/completions HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 20000000\r\n\r\n"
                )
                s.sendall(req)
                resp = s.recv(4096)
                assert b"413" in resp
                assert b"exceeds size limit" in resp.lower()
    finally:
        server.shutdown()
        server.server_close()


def test_generation_numeric_param_validation():
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="mock-model",
    )
    mock_model = MockModel("mock-model")
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url) as client:
            # Negative max_tokens -> 400
            res1 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": -10},
            )
            assert res1.status_code == 400
            assert "max_tokens" in res1.json()["error"]["message"]

            # Excessive max_tokens -> 400
            res2 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 500000},
            )
            assert res2.status_code == 400
            assert "max_tokens" in res2.json()["error"]["message"]

            # Invalid temperature -> 400
            res3 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "temperature": -0.5},
            )
            assert res3.status_code == 400
            assert "temperature" in res3.json()["error"]["message"]

            # Invalid top_p -> 400
            res4 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "top_p": 1.5},
            )
            assert res4.status_code == 400
            assert "top_p" in res4.json()["error"]["message"]
    finally:
        server.shutdown()
        server.server_close()


def test_idle_auto_unload_background_worker():
    cfg = ServerConfig(
        host="127.0.0.1",
        port=get_free_port(),
        model_path="mock-model",
    )
    mock_model = MockModel("mock-model")
    engine = LLMRTEngine(cfg, model=mock_model)

    try:
        engine.idle_ttl_minutes = 1
        engine.pin_model = False
        # Artificially set last_activity_time to 2 minutes ago
        engine.last_activity_time = time.time() - 120

        # The background worker runs every 5 seconds; wait up to 7 seconds for auto-unload
        for _ in range(14):
            time.sleep(0.5)
            if engine.model is None:
                break

        assert engine.model is None
        assert mock_model.closed is True
    finally:
        engine.stop()


def test_hybrid_model_budget_and_kv_stats():
    # Test MLXModelAdapter budget propagation and KV calculation
    mock_inner_model = MagicMock()
    mock_inner_model.config.num_hidden_layers = 24
    mock_inner_model.config.num_key_value_heads = 8
    mock_inner_model.config.head_dim = 128
    mock_inner_model.config.num_experts = 4

    mock_tokenizer = MagicMock()
    mock_tokenizer.encode.return_value = [1, 2, 3, 4]

    adapter = MLXModelAdapter(
        model_path="mock-hybrid",
        model=mock_inner_model,
        tokenizer=mock_tokenizer,
        device_capacity_bytes=1024 * 1024 * 1024 * 8,  # 8GB
        kv_budget_bytes=1024 * 1024 * 512,  # 512MB
    )

    assert adapter.is_moe is True
    assert adapter.device_capacity_bytes == 1024 * 1024 * 1024 * 8
    assert adapter.kv_budget_bytes == 1024 * 1024 * 512

    # kv_stats should report configured kv_budget_bytes
    stats = adapter.kv_stats
    assert stats["kv_budget_bytes"] == 1024 * 1024 * 512
    assert adapter.memory_stats["kv_budget_bytes"] == 1024 * 1024 * 512


def test_tool_call_schema_validation():
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "is_active": {"type": "boolean"},
        },
        "required": ["query"],
    }

    # 1. Valid arguments
    valid, err = validate_tool_arguments({"query": "apple silicon", "limit": 5, "is_active": True}, schema)
    assert valid is True
    assert err is None

    # 2. Missing required field
    valid, err = validate_tool_arguments({"limit": 5}, schema)
    assert valid is False
    assert "Missing required property: 'query'" in err

    # 3. Type mismatch: integer where string expected
    valid, err = validate_tool_arguments({"query": 12345}, schema)
    assert valid is False
    assert "expected string" in err

    # 4. Type mismatch: boolean where integer expected (in Python bool is subclass of int)
    valid, err = validate_tool_arguments({"query": "test", "limit": True}, schema)
    assert valid is False
    assert "expected integer" in err


def test_tool_call_native_and_fenced_parsing():
    tools = [
        {
            "name": "lookup_weather",
            "description": "Look up weather in a city",
            "input_schema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                },
                "required": ["city"],
            },
        }
    ]

    # Model emits Markdown code fence inside <tool_call>
    output_fenced = (
        "Let me check the weather.\n"
        "<tool_call>\n"
        "```json\n"
        '{"name": "lookup_weather", "arguments": {"city": "Tokyo"}}\n'
        "```\n"
        "</tool_call>"
    )
    clean_text, calls = parse_tool_output(output_fenced, tools)
    assert len(calls) == 1
    assert calls[0]["name"] == "lookup_weather"
    assert calls[0]["arguments"] == {"city": "Tokyo"}
    assert clean_text == "Let me check the weather."

    # Model emits Qwen action plugin syntax
    output_qwen = (
        "<|action_start|><|plugin|>"
        '{"name": "lookup_weather", "parameters": {"city": "London"}}'
        "<|action_end|>"
    )
    clean_text, calls = parse_tool_output(output_qwen, tools)
    assert len(calls) == 1
    assert calls[0]["name"] == "lookup_weather"
    assert calls[0]["arguments"] == {"city": "London"}
