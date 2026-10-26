"""Comprehensive test suite for Web UI, Model Discovery, and External App compatibility (Claude Code, Codex, ChatGPT)."""
from __future__ import annotations

import json
import socket
import threading
import time
from typing import Any, Generator

import httpx
import pytest

from llmrt.server.app import (
    LLMRTEngine,
    ServerConfig,
    create_server,
)
from llmrt.server.model_discovery import discover_local_models
from llmrt.server.web_ui import get_web_ui_html


def get_free_port() -> int:
    """Find an available ephemeral port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MockModelForApps:
    """Mock LLM engine generating predictable tokens."""

    def __init__(self, model_name: str = "mock-app-model") -> None:
        self.model_name = model_name
        self.tokenizer = None
        self.multi_layer_decoder = None

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        use_batched_prefill: bool = False,
        repetition_penalty: float = 1.0,
    ) -> Generator[str, None, None]:
        chunks = ["Here", " is", " your", " Python", " code", ":\n", "print('hello')"]
        for i, c in enumerate(chunks):
            if i >= max_new_tokens:
                break
            time.sleep(0.005)
            yield c


@pytest.fixture
def app_server():
    """Spin up an HTTP server for UI and external apps testing."""
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="mock-app-model",
        device_capacity_bytes=2 * 1024 * 1024 * 1024,
        kv_budget_bytes=64 * 1024 * 1024,
        execution_mode="adaptive",
        repetition_penalty=1.15,
    )
    mock = MockModelForApps("mock-app-model")
    engine = LLMRTEngine(cfg, model=mock)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    yield base_url, cfg
    server.shutdown()
    server.server_close()


def test_web_ui_html_rendering():
    """Verify get_web_ui_html returns rich modern HTML with all necessary controls."""
    html = get_web_ui_html()
    assert "<!DOCTYPE html>" in html
    assert "llmrt" in html.lower()
    assert "budget-gb" in html
    assert "kv-budget-mb" in html
    assert "rep-penalty" in html
    assert "Claude Code" in html
    assert "Codex" in html
    assert "ChatGPT" in html
    assert "send-btn" in html
    assert "load-btn" in html
    assert "unload-btn" in html
    assert "RAM Limit (Unified Memory)" in html
    assert "Chat History Memory" in html
    assert "Word Variety (Anti-Repetition)" in html
    assert "Performance Profile" in html


def test_web_ui_endpoint(app_server):
    """Verify GET / returns the Web UI HTML."""
    base_url, _ = app_server
    with httpx.Client(base_url=base_url) as client:
        res = client.get("/")
        assert res.status_code == 200
        assert "text/html" in res.headers["content-type"]
        assert "llmrt" in res.text.lower()
        assert "telemetry-bar" in res.text


def test_api_models_endpoint(app_server):
    """Verify GET /api/models returns list of discovered models."""
    base_url, _ = app_server
    with httpx.Client(base_url=base_url) as client:
        res = client.get("/api/models")
        assert res.status_code == 200
        data = res.json()
        assert "models" in data
        assert isinstance(data["models"], list)
        assert data["active"] == "mock-app-model"


def test_anthropic_messages_sync(app_server):
    """Verify POST /v1/messages returns Claude Code compatible JSON."""
    base_url, _ = app_server
    with httpx.Client(base_url=base_url) as client:
        payload = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "Write hello world in python"}
            ],
            "max_tokens": 10,
            "stream": False,
        }
        res = client.post("/v1/messages", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["type"] == "message"
        assert data["role"] == "assistant"
        assert len(data["content"]) == 1
        assert data["content"][0]["type"] == "text"
        assert len(data["content"][0]["text"]) > 0
        assert data["stop_reason"] == "end_turn"
        assert "usage" in data
        assert data["usage"]["output_tokens"] > 0


def test_anthropic_messages_streaming(app_server):
    """Verify POST /v1/messages returns Claude Code compatible SSE events."""
    base_url, _ = app_server
    with httpx.Client(base_url=base_url) as client:
        payload = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "Write quicksort"}
            ],
            "max_tokens": 10,
            "stream": True,
        }
        with client.stream("POST", "/v1/messages", json=payload) as res:
            assert res.status_code == 200
            assert "text/event-stream" in res.headers["content-type"]

            event_types = []
            deltas = []
            current_event = None

            for line in res.iter_lines():
                line = line.strip()
                if line.startswith("event: "):
                    current_event = line[len("event: "):]
                    event_types.append(current_event)
                elif line.startswith("data: "):
                    data_obj = json.loads(line[len("data: "):])
                    if current_event == "content_block_delta":
                        deltas.append(data_obj["delta"]["text"])

            assert "message_start" in event_types
            assert "content_block_start" in event_types
            assert "content_block_delta" in event_types
            assert "content_block_stop" in event_types
            assert "message_delta" in event_types
            assert "message_stop" in event_types
            assert len(deltas) > 0


def test_openai_chat_completions_for_codex(app_server):
    """Verify POST /v1/chat/completions returns OpenAI-compatible stream for Codex/ChatGPT."""
    base_url, _ = app_server
    with httpx.Client(base_url=base_url) as client:
        payload = {
            "model": "gpt-4",
            "messages": [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "def fib(n):"}
            ],
            "max_tokens": 10,
            "stream": True,
        }
        with client.stream("POST", "/v1/chat/completions", json=payload) as res:
            assert res.status_code == 200
            assert "text/event-stream" in res.headers["content-type"]

            collected_chunks = []
            done_seen = False
            for line in res.iter_lines():
                line = line.strip()
                if not line.startswith("data: "):
                    continue
                raw = line[len("data: "):]
                if raw == "[DONE]":
                    done_seen = True
                    break
                c = json.loads(raw)
                delta = c["choices"][0]["delta"].get("content", "")
                if delta:
                    collected_chunks.append(delta)

            assert done_seen
            assert len(collected_chunks) > 0


def test_model_discovery():
    """Verify model discovery scans local directories correctly."""
    models = discover_local_models()
    assert isinstance(models, list)
    assert len(models) >= 1
    for m in models:
        assert "id" in m
        assert "name" in m
        assert "path" in m
        assert "size_gb" in m


def test_api_models_unload_and_load(app_server):
    """Verify POST /api/models/unload evicts model and guards against inference without loaded model."""
    base_url, _ = app_server
    with httpx.Client(base_url=base_url) as client:
        # 1. Unload the model
        unload_res = client.post("/api/models/unload")
        assert unload_res.status_code == 200
        unload_data = unload_res.json()
        assert unload_data["status"] == "ok"
        assert unload_data["is_loaded"] is False

        # 2. Check /api/models confirms is_loaded: False
        models_res = client.get("/api/models")
        assert models_res.status_code == 200
        models_data = models_res.json()
        assert models_data["is_loaded"] is False
        assert models_data["active"] is None

        # 3. Chat completion must return 400 when no model is loaded
        chat_res = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]}
        )
        assert chat_res.status_code == 400
        assert "No model is currently loaded" in chat_res.json()["error"]["message"]

        # 4. Anthropic /v1/messages must return 400 when no model is loaded
        anth_res = client.post(
            "/v1/messages",
            json={"messages": [{"role": "user", "content": "hi"}]}
        )
        assert anth_res.status_code == 400
        assert "No model is currently loaded" in anth_res.json()["error"]["message"]


def test_lazy_load_idle_startup():
    """Verify server created with lazy_load=True starts with no model running in RAM."""
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="mock-app-model",
        lazy_load=True,
    )
    engine = LLMRTEngine(cfg)
    assert engine.model is None  # 0 MB model weights loaded
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url) as client:
            res = client.get("/api/models")
            assert res.status_code == 200
            data = res.json()
            assert data["is_loaded"] is False
            assert data["active"] is None
    finally:
        server.shutdown()
        server.server_close()

