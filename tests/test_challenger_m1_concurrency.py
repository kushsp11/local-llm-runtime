"""Empirical Adversarial Concurrency and Lifecycle Tests for Decomposed Server.

Tests:
1. Ephemeral server startup & shutdown.
2. Concurrent multi-client traffic across /v1/chat/completions, /v1/messages, and /v1/responses.
3. Thread serialization verification under engine._lock.
4. Client disconnect / broken pipe handling during SSE streaming for all 3 endpoints.
5. Burst client disconnections stress test.
6. Model unload and load lifecycle handling under traffic and edge cases.
"""
from __future__ import annotations

import concurrent.futures
import json
import socket
import tempfile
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
    """Find an available ephemeral port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ConcurrentlyMonitoredMockModel:
    """Mock model that detects concurrent executions and counts total calls."""

    def __init__(self, model_name: str = "monitored-mock-model") -> None:
        self.model_name = model_name
        self.tokenizer = None
        self.multi_layer_decoder = None
        self._lock = threading.Lock()
        self.active_executions = 0
        self.max_concurrent_executions = 0
        self.total_calls = 0
        self.chunks = [f"token_{i}" for i in range(20)]

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        use_batched_prefill: bool = False,
        **kwargs: Any,
    ) -> Generator[str, None, None]:
        with self._lock:
            self.active_executions += 1
            if self.active_executions > self.max_concurrent_executions:
                self.max_concurrent_executions = self.active_executions
            self.total_calls += 1

        try:
            for i, chunk in enumerate(self.chunks):
                if i >= max_new_tokens:
                    break
                time.sleep(0.015)  # Simulate generation step
                yield chunk + " "
        finally:
            with self._lock:
                self.active_executions -= 1


@pytest.fixture
def ephemeral_server():
    """Spin up an ephemeral server with concurrency monitoring."""
    from llmrt.server.server import ReusableThreadingServer
    ReusableThreadingServer.request_queue_size = 64

    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="monitored-mock-model",
        device_capacity_bytes=1024 * 1024 * 1024,
        kv_budget_bytes=64 * 1024 * 1024,
    )
    mock_model = ConcurrentlyMonitoredMockModel("monitored-mock-model")
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    yield base_url, engine, mock_model, port
    server.shutdown()
    server.server_close()


def test_server_startup_and_health(ephemeral_server):
    """Verify ephemeral server starts up and responds to basic endpoints."""
    base_url, engine, mock_model, _ = ephemeral_server
    with httpx.Client(base_url=base_url) as client:
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json().get("status") == "ok"

        res = client.get("/v1/models")
        assert res.status_code == 200
        data = res.json()
        assert "data" in data
        assert data["data"][0]["id"] == "monitored-mock-model"


def test_concurrent_multi_client_interleaving(ephemeral_server):
    """Verify concurrent multi-client requests across OpenAI, Claude, and Codex routes.

    Ensures:
    - All 30 concurrent requests return 200 OK.
    - Responses have expected shapes.
    - engine._lock prevents concurrent model execution (max_concurrent_executions == 1).
    """
    base_url, engine, mock_model, _ = ephemeral_server

    results: list[dict[str, Any]] = []
    errors: list[str] = []

    def make_request(idx: int, req_type: str) -> None:
        try:
            with httpx.Client(base_url=base_url, timeout=30.0) as client:
                if req_type == "chat_sync":
                    res = client.post(
                        "/v1/chat/completions",
                        json={
                            "messages": [{"role": "user", "content": f"chat sync {idx}"}],
                            "max_tokens": 8,
                            "stream": False,
                        },
                    )
                    assert res.status_code == 200, f"Status {res.status_code}: {res.text}"
                    data = res.json()
                    assert data["object"] == "chat.completion"
                    assert "choices" in data and len(data["choices"]) > 0
                    assert len(data["choices"][0]["message"]["content"]) > 0
                    results.append({"type": req_type, "idx": idx, "status": res.status_code})

                elif req_type == "chat_stream":
                    with client.stream(
                        "POST",
                        "/v1/chat/completions",
                        json={
                            "messages": [{"role": "user", "content": f"chat stream {idx}"}],
                            "max_tokens": 8,
                            "stream": True,
                        },
                    ) as res:
                        assert res.status_code == 200
                        chunks = [line for line in res.iter_lines() if line.startswith("data: ")]
                        assert len(chunks) > 0
                        assert chunks[-1] == "data: [DONE]"
                        results.append({"type": req_type, "idx": idx, "status": res.status_code})

                elif req_type == "messages_sync":
                    res = client.post(
                        "/v1/messages",
                        json={
                            "messages": [{"role": "user", "content": f"messages sync {idx}"}],
                            "max_tokens": 8,
                            "stream": False,
                        },
                    )
                    assert res.status_code == 200
                    data = res.json()
                    assert data["type"] == "message"
                    assert "content" in data and len(data["content"]) > 0
                    results.append({"type": req_type, "idx": idx, "status": res.status_code})

                elif req_type == "messages_stream":
                    with client.stream(
                        "POST",
                        "/v1/messages",
                        json={
                            "messages": [{"role": "user", "content": f"messages stream {idx}"}],
                            "max_tokens": 8,
                            "stream": True,
                        },
                    ) as res:
                        assert res.status_code == 200
                        events = [line for line in res.iter_lines() if line.startswith("event: ")]
                        assert "event: message_start" in events
                        assert "event: message_stop" in events
                        results.append({"type": req_type, "idx": idx, "status": res.status_code})

                elif req_type == "responses_sync":
                    res = client.post(
                        "/v1/responses",
                        json={
                            "input": f"responses sync {idx}",
                            "max_output_tokens": 8,
                            "stream": False,
                        },
                    )
                    assert res.status_code == 200
                    data = res.json()
                    assert data["object"] == "response"
                    assert data["status"] == "completed"
                    results.append({"type": req_type, "idx": idx, "status": res.status_code})

                elif req_type == "responses_stream":
                    with client.stream(
                        "POST",
                        "/v1/responses",
                        json={
                            "input": f"responses stream {idx}",
                            "max_output_tokens": 8,
                            "stream": True,
                        },
                    ) as res:
                        assert res.status_code == 200
                        events = [line for line in res.iter_lines() if line.startswith("event: ")]
                        assert "event: response.created" in events
                        assert "event: response.completed" in events
                        results.append({"type": req_type, "idx": idx, "status": res.status_code})

        except Exception as exc:
            errors.append(f"Request {req_type} #{idx} failed: {exc}")

    # Launch 30 requests concurrently (5 of each type)
    tasks = []
    types = ["chat_sync", "chat_stream", "messages_sync", "messages_stream", "responses_sync", "responses_stream"]
    for i in range(5):
        for t_type in types:
            tasks.append((i, t_type))

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(make_request, idx, t_type) for idx, t_type in tasks]
        concurrent.futures.wait(futures)

    assert len(errors) == 0, f"Encountered {len(errors)} errors: {errors}"
    assert len(results) == 30, f"Expected 30 results, got {len(results)}"

    # Check strict thread serialization under engine._lock
    assert mock_model.max_concurrent_executions == 1, (
        f"Race condition detected! max_concurrent_executions was {mock_model.max_concurrent_executions}, expected 1"
    )
    assert mock_model.active_executions == 0


def _raw_disconnect_test(port: int, path: str, payload: dict[str, Any]) -> None:
    """Helper to send request via raw socket and terminate connection mid-stream."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect(("127.0.0.1", port))

    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body

    s.sendall(req)

    # Read partial response (status + first chunk)
    received = b""
    while b"\n" not in received:
        chunk = s.recv(256)
        if not chunk:
            break
        received += chunk

    assert b"200 OK" in received or b"HTTP/1.1 200" in received

    # Abruptly close socket with RST
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
    s.close()
    time.sleep(0.1)


def test_client_disconnect_during_chat_streaming(ephemeral_server):
    """Verify broken pipe during /v1/chat/completions streaming is handled cleanly."""
    base_url, engine, mock_model, port = ephemeral_server

    payload = {
        "messages": [{"role": "user", "content": "disconnect test"}],
        "max_tokens": 15,
        "stream": True,
    }
    _raw_disconnect_test(port, "/v1/chat/completions", payload)

    # Verify server is responsive and lock is freed
    with httpx.Client(base_url=base_url) as client:
        res = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "post-disconnect"}], "max_tokens": 4},
            timeout=5.0,
        )
        assert res.status_code == 200
        assert mock_model.active_executions == 0


def test_client_disconnect_during_messages_streaming(ephemeral_server):
    """Verify broken pipe during /v1/messages streaming is handled cleanly."""
    base_url, engine, mock_model, port = ephemeral_server

    payload = {
        "messages": [{"role": "user", "content": "disconnect messages"}],
        "max_tokens": 15,
        "stream": True,
    }
    _raw_disconnect_test(port, "/v1/messages", payload)

    # Verify server is responsive and lock is freed
    with httpx.Client(base_url=base_url) as client:
        res = client.post(
            "/v1/messages",
            json={"messages": [{"role": "user", "content": "post-disconnect"}], "max_tokens": 4},
            timeout=5.0,
        )
        assert res.status_code == 200
        assert mock_model.active_executions == 0


def test_client_disconnect_during_responses_streaming(ephemeral_server):
    """Verify broken pipe during /v1/responses streaming is handled cleanly."""
    base_url, engine, mock_model, port = ephemeral_server

    payload = {
        "input": "disconnect responses",
        "max_output_tokens": 15,
        "stream": True,
    }
    _raw_disconnect_test(port, "/v1/responses", payload)

    # Verify server is responsive and lock is freed
    with httpx.Client(base_url=base_url) as client:
        res = client.post(
            "/v1/responses",
            json={"input": "post-disconnect", "max_output_tokens": 4},
            timeout=5.0,
        )
        assert res.status_code == 200
        assert mock_model.active_executions == 0


def test_burst_client_disconnects_stress(ephemeral_server):
    """Stress test: 10 concurrent clients disconnecting abruptly mid-stream."""
    base_url, engine, mock_model, port = ephemeral_server

    initial_threads = threading.active_count()

    def disconnect_client(idx: int) -> None:
        payload = {
            "messages": [{"role": "user", "content": f"burst disconnect {idx}"}],
            "max_tokens": 15,
            "stream": True,
        }
        _raw_disconnect_test(port, "/v1/chat/completions", payload)

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(disconnect_client, i) for i in range(10)]
        concurrent.futures.wait(futures)

    # Wait for any server worker threads to complete and settle
    time.sleep(0.5)

    # Verify server is fully functional
    with httpx.Client(base_url=base_url) as client:
        res = client.get("/health")
        assert res.status_code == 200

        res = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "post-burst check"}], "max_tokens": 4},
        )
        assert res.status_code == 200

    assert mock_model.active_executions == 0


def test_model_unload_and_load_lifecycle(ephemeral_server):
    """Verify /api/models/unload and /api/models/load under load and edge cases."""
    base_url, engine, mock_model, _ = ephemeral_server

    with httpx.Client(base_url=base_url) as client:
        # 1. Unload model
        res = client.post("/api/models/unload")
        assert res.status_code == 200
        assert res.json().get("status") == "ok"
        assert engine.model is None

        # 2. Query while unloaded: should return clean 400 error instead of hanging or crashing
        res = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "should fail"}], "max_tokens": 4},
        )
        assert res.status_code == 400
        assert "No model is currently loaded" in res.text

        # 3. Test invalid load requests (non-existent model path)
        res = client.post(
            "/api/models/load",
            json={"model_path": "/path/to/nowhere/nonexistent", "budget_gb": 4.0},
        )
        assert res.status_code == 400
        assert "not found" in res.text.lower()

        # 4. Test invalid parameters (budget_gb <= 0, rep_pen < 1.0)
        with tempfile.TemporaryDirectory() as tmp_dir:
            dummy = Path(tmp_dir) / "dummy_model"
            dummy.mkdir()
            (dummy / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
            (dummy / "model.safetensors").touch()

            res = client.post(
                "/api/models/load",
                json={"model_path": str(dummy), "budget_gb": -1.0},
            )
            assert res.status_code == 400

            res = client.post(
                "/api/models/load",
                json={"model_path": str(dummy), "repetition_penalty": 0.5},
            )
            assert res.status_code == 400

        # 5. Reload model
        def fake_switch(new_cfg):
            engine.config = new_cfg
            engine.model_name = new_cfg.model_path
            engine.model = ConcurrentlyMonitoredMockModel(new_cfg.model_path)

        engine.switch_model = fake_switch

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_p = Path(tmp_dir) / "reloaded_model"
            model_p.mkdir()
            (model_p / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
            (model_p / "model.safetensors").touch()

            res = client.post(
                "/api/models/load",
                json={"model_path": str(model_p), "budget_gb": 4.0, "kv_budget_mb": 256.0},
            )
            assert res.status_code == 200
            assert res.json().get("status") == "ok"

            # 6. Verify server is healthy and can generate again
            res = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "post-reload test"}], "max_tokens": 4},
            )
            assert res.status_code == 200
            assert "choices" in res.json()


def test_model_unload_while_streaming_active(ephemeral_server):
    """Adversarial race test: call /api/models/unload while a streaming request is in-flight.

    Verifies:
    - engine._lock blocks unload until active stream finishes cleanly.
    - Active stream completes without being aborted mid-chunk.
    - Subsequent request sees unloaded model (400 Bad Request) cleanly.
    """
    base_url, engine, mock_model, _ = ephemeral_server

    stream_chunks: list[str] = []
    stream_done = threading.Event()
    unload_res: dict[str, Any] = {}

    def run_stream():
        with httpx.Client(base_url=base_url, timeout=10.0) as client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "slow stream"}], "max_tokens": 10, "stream": True},
            ) as res:
                assert res.status_code == 200
                for line in res.iter_lines():
                    if line.startswith("data: "):
                        stream_chunks.append(line)
        stream_done.set()

    def run_unload():
        # Wait until stream has started and acquired engine lock
        time.sleep(0.05)
        with httpx.Client(base_url=base_url, timeout=10.0) as client:
            res = client.post("/api/models/unload")
            unload_res["status_code"] = res.status_code
            unload_res["body"] = res.json()

    t_stream = threading.Thread(target=run_stream)
    t_unload = threading.Thread(target=run_unload)

    t_stream.start()
    t_unload.start()

    t_stream.join(timeout=5.0)
    t_unload.join(timeout=5.0)

    assert stream_done.is_set(), "Streaming request did not finish"
    assert len(stream_chunks) > 0, "Streaming request received no chunks"
    assert stream_chunks[-1] == "data: [DONE]"

    assert unload_res.get("status_code") == 200
    assert unload_res.get("body", {}).get("is_loaded") is False

    # Immediate next request returns 400 because model is now unloaded
    with httpx.Client(base_url=base_url) as client:
        res = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "should fail now"}], "max_tokens": 4},
        )
        assert res.status_code == 400
        assert "No model is currently loaded" in res.text


def test_malformed_json_under_concurrent_streaming(ephemeral_server):
    """Verify malformed JSON requests do not disrupt active streaming generation."""
    base_url, engine, mock_model, _ = ephemeral_server

    stream_success = []

    def run_valid_stream():
        with httpx.Client(base_url=base_url, timeout=10.0) as client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "stream"}], "max_tokens": 8, "stream": True},
            ) as res:
                if res.status_code == 200:
                    stream_success.append(True)

    def send_malformed():
        time.sleep(0.02)
        with httpx.Client(base_url=base_url) as client:
            # Send invalid JSON
            res = client.post(
                "/v1/chat/completions",
                content=b'{"messages": [{"role": "user", "content": "unclosed',
                headers={"Content-Type": "application/json"},
            )
            assert res.status_code == 400
            assert "Malformed JSON" in res.text

    t1 = threading.Thread(target=run_valid_stream)
    t2 = threading.Thread(target=send_malformed)

    t1.start()
    t2.start()

    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert len(stream_success) == 1


def test_api_key_auth_under_concurrency():
    """Verify API key authentication enforcement under concurrent requests."""
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="monitored-mock-model",
        device_capacity_bytes=1024 * 1024 * 1024,
        kv_budget_bytes=64 * 1024 * 1024,
        api_key="secret-key-xyz",
    )
    mock_model = ConcurrentlyMonitoredMockModel("monitored-mock-model")
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        def auth_request(has_auth: bool):
            headers = {"Authorization": "Bearer secret-key-xyz"} if has_auth else {}
            with httpx.Client(base_url=base_url, headers=headers) as client:
                res = client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "auth test"}], "max_tokens": 4},
                )
                if has_auth:
                    assert res.status_code == 200
                else:
                    assert res.status_code == 401

        tasks = [True, False, True, False, True, False]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(auth_request, tasks))

    finally:
        server.shutdown()
        server.server_close()

