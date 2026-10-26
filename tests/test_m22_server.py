"""Milestone M22 — OpenAI-Compatible Local HTTP Server Tests.

Validates the complete M22 specification:
1. Healthcheck endpoints (/health, /v1/health)
2. OpenAI model catalog (/v1/models)
3. CORS preflight (OPTIONS) and Access-Control headers
4. Optional API key authentication (Bearer token)
5. Synchronous Chat Completion (/v1/chat/completions)
6. Streaming Chat Completion SSE (/v1/chat/completions stream=True)
7. Synchronous Text Completion (/v1/completions)
8. Streaming Text Completion SSE (/v1/completions stream=True)
9. Systems telemetry HTTP headers injection
10. Error handling (malformed JSON, missing fields, 404 endpoints)
11. End-to-end real model execution over HTTP
"""
from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path
from typing import Any, Generator

import httpx
import pytest

from llmrt.server.app import (
    LLMRTEngine,
    ServerConfig,
    create_server,
)


def get_free_port() -> int:
    """Find an available port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MockCausalLM:
    """Fast, deterministic mock CausalLM for rapid unit testing."""

    def __init__(self, model_name: str = "mock-llm-135m") -> None:
        self.model_name = model_name
        self.tokenizer = None
        self.multi_layer_decoder = None

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        use_batched_prefill: bool = False,
    ) -> Generator[str, None, None]:
        tokens = ["The", " answer", " is", " 42", "."]
        for i, t in enumerate(tokens):
            if i >= max_new_tokens:
                break
            time.sleep(0.01)
            yield t

    def generate_speculative_stream(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        draft_k: int = 4,
    ) -> Generator[str, None, None]:
        tokens = ["Speculative", " response", " verified", " cleanly", "!"]
        for i, t in enumerate(tokens):
            if i >= max_new_tokens:
                break
            time.sleep(0.005)
            yield t


@pytest.fixture
def mock_server():
    """Spin up an HTTP server backed by MockCausalLM on an ephemeral port."""
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="test-mock-model",
        device_capacity_bytes=1024 * 1024 * 1024,
        kv_budget_bytes=64 * 1024 * 1024,
        quantize_weights=True,
        quant_bits=4,
        speculative=False,
    )
    mock_model = MockCausalLM("test-mock-model")
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    yield base_url, cfg

    server.shutdown()
    server.server_close()


def test_health_endpoints(mock_server):
    base_url, cfg = mock_server
    with httpx.Client(base_url=base_url) as client:
        # /health
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["model"] == "test-mock-model"
        assert data["quantization"] == "INT4"

        # /v1/health
        res_v1 = client.get("/v1/health")
        assert res_v1.status_code == 200
        assert res_v1.json() == data


def test_models_catalog(mock_server):
    base_url, cfg = mock_server
    with httpx.Client(base_url=base_url) as client:
        res = client.get("/v1/models")
        assert res.status_code == 200
        data = res.json()
        assert data["object"] == "list"
        assert len(data["data"]) == 1
        model_entry = data["data"][0]
        assert model_entry["id"] == "test-mock-model"
        assert model_entry["object"] == "model"
        assert model_entry["owned_by"] == "llmrt"


def test_cors_options(mock_server):
    base_url, cfg = mock_server
    with httpx.Client(base_url=base_url) as client:
        res = client.options("/v1/chat/completions")
        assert res.status_code == 204
        assert res.headers["Access-Control-Allow-Origin"] == "*"
        assert "POST" in res.headers["Access-Control-Allow-Methods"]
        assert "Content-Type" in res.headers["Access-Control-Allow-Headers"]


def test_auth_api_key():
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="auth-model",
        api_key="secret-llmrt-key",
    )
    mock_model = MockCausalLM("auth-model")
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url) as client:
            # Without auth
            res = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
            assert res.status_code == 401
            assert "Invalid or missing" in res.json()["error"]["message"]

            # With valid Bearer auth
            res_auth = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer secret-llmrt-key"},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            assert res_auth.status_code == 200
            assert res_auth.json()["object"] == "chat.completion"
    finally:
        server.shutdown()
        server.server_close()


def test_chat_completions_sync(mock_server):
    base_url, cfg = mock_server
    with httpx.Client(base_url=base_url) as client:
        payload = {
            "model": "test-mock-model",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the answer?"},
            ],
            "max_tokens": 10,
            "stream": False,
        }
        res = client.post("/v1/chat/completions", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["object"] == "chat.completion"
        assert data["id"].startswith("chatcmpl-")
        assert len(data["choices"]) == 1
        msg = data["choices"][0]["message"]
        assert msg["role"] == "assistant"
        assert msg["content"] == "The answer is 42."
        assert data["choices"][0]["finish_reason"] == "stop"
        assert data["usage"]["completion_tokens"] == 5
        assert data["usage"]["total_tokens"] > 5

        # Check telemetry headers
        assert "x-llmrt-headroom-ratio" in res.headers
        assert "x-llmrt-scheduling-mode" in res.headers
        assert "x-llmrt-tok-per-sec" in res.headers
        assert "x-llmrt-quantized" in res.headers
        assert res.headers["x-llmrt-quantized"] == "INT4"


def test_chat_completions_stream(mock_server):
    base_url, cfg = mock_server
    with httpx.Client(base_url=base_url) as client:
        payload = {
            "model": "test-mock-model",
            "messages": [{"role": "user", "content": "Stream to me"}],
            "max_tokens": 10,
            "stream": True,
        }
        with client.stream("POST", "/v1/chat/completions", json=payload) as res:
            assert res.status_code == 200
            assert "text/event-stream" in res.headers["content-type"]

            chunks = []
            done_received = False
            for line in res.iter_lines():
                line = line.strip()
                if not line or not line.startswith("data: "):
                    continue
                content = line[len("data: "):]
                if content == "[DONE]":
                    done_received = True
                    break
                parsed = json.loads(content)
                assert parsed["object"] == "chat.completion.chunk"
                delta = parsed["choices"][0]["delta"]
                if "content" in delta and delta["content"]:
                    chunks.append(delta["content"])

            assert done_received
            assert "".join(chunks) == "The answer is 42."


def test_text_completions_sync(mock_server):
    base_url, cfg = mock_server
    with httpx.Client(base_url=base_url) as client:
        payload = {
            "model": "test-mock-model",
            "prompt": "Once upon a time",
            "max_tokens": 8,
            "stream": False,
        }
        res = client.post("/v1/completions", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["object"] == "text_completion"
        assert data["choices"][0]["text"] == "The answer is 42."
        assert data["choices"][0]["finish_reason"] == "stop"


def test_text_completions_stream(mock_server):
    base_url, cfg = mock_server
    with httpx.Client(base_url=base_url) as client:
        payload = {
            "model": "test-mock-model",
            "prompt": "Test stream",
            "max_tokens": 5,
            "stream": True,
        }
        with client.stream("POST", "/v1/completions", json=payload) as res:
            assert res.status_code == 200
            assert "text/event-stream" in res.headers["content-type"]

            collected_texts = []
            done_seen = False
            for line in res.iter_lines():
                line = line.strip()
                if not line.startswith("data: "):
                    continue
                raw = line[len("data: "):]
                if raw == "[DONE]":
                    done_seen = True
                    break
                chunk_obj = json.loads(raw)
                assert chunk_obj["object"] == "text_completion"
                text = chunk_obj["choices"][0]["text"]
                if text:
                    collected_texts.append(text)

            assert done_seen
            assert "".join(collected_texts) == "The answer is 42."


def test_speculative_execution_switch(mock_server):
    base_url, cfg = mock_server
    with httpx.Client(base_url=base_url) as client:
        # Request speculative decoding via JSON field
        res = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Fast speculation"}],
                "speculative": True,
            },
        )
        assert res.status_code == 200
        assert res.json()["choices"][0]["message"]["content"] == "Speculative response verified cleanly!"

        # Request speculative decoding via custom header
        res_h = client.post(
            "/v1/chat/completions",
            headers={"x-llmrt-speculative": "true"},
            json={"messages": [{"role": "user", "content": "Fast speculation header"}]},
        )
        assert res_h.status_code == 200
        assert res_h.json()["choices"][0]["message"]["content"] == "Speculative response verified cleanly!"


def test_error_handling(mock_server):
    base_url, cfg = mock_server
    with httpx.Client(base_url=base_url) as client:
        # 404 on nonexistent endpoint
        res_404 = client.get("/v1/nonexistent")
        assert res_404.status_code == 404
        assert res_404.json()["error"]["code"] == 404

        # 400 on malformed JSON
        res_bad_json = client.post(
            "/v1/chat/completions",
            content=b"{invalid-json",
            headers={"Content-Type": "application/json"},
        )
        assert res_bad_json.status_code == 400

        # 400 on missing messages
        res_missing = client.post("/v1/chat/completions", json={"prompt": "wrong field"})
        assert res_missing.status_code == 400


def test_real_model_e2e_server():
    """End-to-end integration test of llmrt serve with SmolLM2-135M."""
    model_dir = Path("models/SmolLM2-135M")
    if not model_dir.exists():
        pytest.skip("models/SmolLM2-135M not available")

    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path=str(model_dir),
        device_capacity_bytes=512 * 1024 * 1024,  # 512 MB
        kv_budget_bytes=16 * 1024 * 1024,
        execution_mode="segmented",
    )
    server = create_server(cfg)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.3)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url, timeout=30.0) as client:
            # 1. Health
            health_res = client.get("/health")
            assert health_res.status_code == 200
            assert health_res.json()["model"] == str(model_dir)

            # 2. Synchronous Chat
            chat_res = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 4,
                    "stream": False,
                },
            )
            assert chat_res.status_code == 200
            data = chat_res.json()
            assert data["object"] == "chat.completion"
            assert len(data["choices"][0]["message"]["content"]) > 0
            assert float(chat_res.headers["x-llmrt-tok-per-sec"]) > 0

            # 3. Streaming Chat
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "Hi"}],
                    "max_tokens": 3,
                    "stream": True,
                },
            ) as stream_res:
                assert stream_res.status_code == 200
                chunks = []
                for line in stream_res.iter_lines():
                    line = line.strip()
                    if not line.startswith("data: "):
                        continue
                    payload_part = line[len("data: "):]
                    if payload_part == "[DONE]":
                        break
                    c = json.loads(payload_part)
                    chunk_text = c["choices"][0]["delta"].get("content", "")
                    if chunk_text:
                        chunks.append(chunk_text)
                assert len(chunks) > 0
    finally:
        server.shutdown()
        server.server_close()
