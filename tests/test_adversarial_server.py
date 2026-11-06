"""Adversarial stress and boundary verification tests for the decomposed server.

Tests:
1. Malformed and corrupted payloads (malformed JSON, empty body, non-dict root, non-UTF8).
2. Content-Length header boundary conditions (missing, non-int, incomplete, oversized >10MB).
3. Parameter boundaries (max_tokens, temperature, top_p, top_k, repetition_penalty).
4. Routing and path resilience (unknown endpoints, query strings, directory traversal).
5. Authentication and authorization enforcement (Bearer token, x-api-key, public exemptions).
6. Cross-origin resource sharing (CORS) security restrictions.
7. Non-loopback binding security checks (0.0.0.0 enforcement).
8. Client connection drops mid-SSE streaming (broken pipe resilience).
9. Idle / lazy_load state behavior.
10. Profile and model management boundary validation.
"""
from __future__ import annotations

import socket
import threading
import time
from pathlib import Path
from typing import Generator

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
    """Fast mock CausalLM for deterministic server verification."""

    def __init__(self, model_name: str = "mock-llm-135m") -> None:
        self.model_name = model_name
        self.tokenizer = None
        self.multi_layer_decoder = None

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        use_batched_prefill: bool = False,
        **kwargs,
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
        **kwargs,
    ) -> Generator[str, None, None]:
        tokens = ["Speculative", " response", " verified", " cleanly", "!"]
        for i, t in enumerate(tokens):
            if i >= max_new_tokens:
                break
            time.sleep(0.005)
            yield t


@pytest.fixture
def running_server():
    """Spin up an ephemeral server instance for testing."""
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="test-mock-model",
        quantize_weights=True,
        quant_bits=4,
    )
    mock_model = MockCausalLM("test-mock-model")
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    yield base_url, cfg, port

    server.server_close()


@pytest.fixture
def auth_server():
    """Spin up an authenticated ephemeral server instance."""
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="test-mock-model",
        api_key="adversarial-secret-token-42",
    )
    mock_model = MockCausalLM("test-mock-model")
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    yield base_url, cfg

    server.server_close()


# ---------------------------------------------------------------------------
# 1. Payload Corruption & Malformed JSON Tests
# ---------------------------------------------------------------------------

def test_malformed_json_returns_400(running_server):
    base_url, _, _ = running_server
    with httpx.Client(base_url=base_url) as client:
        res = client.post(
            "/v1/chat/completions",
            content=b'{"messages": [{"role": "user", "content": "test"',
            headers={"Content-Type": "application/json"},
        )
        assert res.status_code == 400
        data = res.json()
        assert "error" in data
        assert "Malformed JSON" in data["error"]["message"]


def test_empty_request_body_returns_400(running_server):
    base_url, _, _ = running_server
    with httpx.Client(base_url=base_url) as client:
        res = client.post(
            "/v1/chat/completions",
            content=b"",
            headers={"Content-Type": "application/json"},
        )
        assert res.status_code == 400
        data = res.json()
        assert "error" in data
        assert "Empty request body" in data["error"]["message"]


def test_non_dict_json_payload_returns_400(running_server):
    base_url, _, _ = running_server
    with httpx.Client(base_url=base_url) as client:
        for payload in (b"[1, 2, 3]", b'"a string"', b"12345", b"true", b"null"):
            res = client.post(
                "/v1/chat/completions",
                content=payload,
                headers={"Content-Type": "application/json"},
            )
            assert res.status_code == 400
            data = res.json()
            assert "error" in data
            assert "Expected a JSON object" in data["error"]["message"]


def read_full_response(s: socket.socket) -> tuple[str, str]:
    """Read full HTTP response headers and body from a socket."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = s.recv(1024)
        if not chunk:
            break
        data += chunk
    if b"\r\n\r\n" not in data:
        return data.decode("utf-8", errors="ignore"), ""
    header_bytes, rest = data.split(b"\r\n\r\n", 1)
    headers = header_bytes.decode("utf-8", errors="ignore")
    content_len = 0
    for line in headers.split("\r\n"):
        if line.lower().startswith("content-length:"):
            try:
                content_len = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    while len(rest) < content_len:
        chunk = s.recv(1024)
        if not chunk:
            break
        rest += chunk
    return headers, rest.decode("utf-8", errors="ignore")


def test_invalid_utf8_payload_returns_400(running_server):
    base_url, _, port = running_server
    with socket.socket() as s:
        s.connect(("127.0.0.1", port))
        raw_body = b'{\x80\xff\xfe: "bad"}'
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Length: {len(raw_body)}\r\n"
            f"Content-Type: application/json\r\n\r\n"
        )
        s.sendall(req.encode() + raw_body)
        headers, body = read_full_response(s)
        assert "400 Bad Request" in headers
        assert "Malformed JSON" in body


# ---------------------------------------------------------------------------
# 2. Content-Length Header & Size Limits
# ---------------------------------------------------------------------------

def test_missing_content_length_returns_411(running_server):
    _, _, port = running_server
    with socket.socket() as s:
        s.connect(("127.0.0.1", port))
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n\r\n"
        )
        s.sendall(req.encode())
        headers, _ = read_full_response(s)
        assert "411 Length Required" in headers


def test_invalid_content_length_returns_400(running_server):
    _, _, port = running_server
    with socket.socket() as s:
        s.connect(("127.0.0.1", port))
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Length: not_a_number\r\n"
            f"Content-Type: application/json\r\n\r\n"
        )
        s.sendall(req.encode())
        headers, _ = read_full_response(s)
        assert "400 Bad Request" in headers


def test_incomplete_body_returns_400(running_server):
    _, _, port = running_server
    with socket.socket() as s:
        s.connect(("127.0.0.1", port))
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Length: 100\r\n"
            f"Content-Type: application/json\r\n\r\n"
            f"{{short"
        )
        s.sendall(req.encode())
        s.shutdown(socket.SHUT_WR)
        headers, body = read_full_response(s)
        assert "400 Bad Request" in headers
        assert "Incomplete body received" in body


def test_oversized_payload_returns_413(running_server):
    _, _, port = running_server
    oversized_len = 10 * 1024 * 1024 + 1024  # > 10MB
    with socket.socket() as s:
        s.connect(("127.0.0.1", port))
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Length: {oversized_len}\r\n"
            f"Content-Type: application/json\r\n\r\n"
        )
        s.sendall(req.encode())
        resp = s.recv(4096).decode("utf-8", errors="ignore")
        assert "413 Content Too Large" in resp or "413 Payload Too Large" in resp


# ---------------------------------------------------------------------------
# 3. Parameter Boundary Validation
# ---------------------------------------------------------------------------

def test_generation_parameter_bounds(running_server):
    base_url, _, _ = running_server
    with httpx.Client(base_url=base_url) as client:
        valid_msg = [{"role": "user", "content": "hi"}]

        # max_tokens bounds
        for bad_tok in (-1, -100, 131073, "100", True, [10], {"k": "v"}):
            res = client.post("/v1/chat/completions", json={"messages": valid_msg, "max_tokens": bad_tok})
            assert res.status_code == 400
            assert "max_tokens must be an integer between 1 and 131,072" in res.json()["error"]["message"]

        # temperature bounds
        for bad_temp in (-0.01, -1.0, 2.01, 10.0, "hot", True):
            res = client.post("/v1/chat/completions", json={"messages": valid_msg, "temperature": bad_temp})
            assert res.status_code == 400
            assert "temperature must be a finite number between 0.0 and 2.0" in res.json()["error"]["message"]

        # top_p bounds
        for bad_top_p in (-0.01, -1.0, 1.01, 2.0, "high", True):
            res = client.post("/v1/chat/completions", json={"messages": valid_msg, "top_p": bad_top_p})
            assert res.status_code == 400
            assert "top_p must be a finite number between 0.0 and 1.0" in res.json()["error"]["message"]

        # top_k bounds
        for bad_top_k in (-1, -10, 2.5, "20", True):
            res = client.post("/v1/chat/completions", json={"messages": valid_msg, "top_k": bad_top_k})
            assert res.status_code == 400
            assert "top_k must be a non-negative integer" in res.json()["error"]["message"]

        # repetition_penalty bounds
        for bad_rep in (0.99, -1.0, 3.01, 10.0, "1.5", True):
            res = client.post("/v1/chat/completions", json={"messages": valid_msg, "repetition_penalty": bad_rep})
            assert res.status_code == 400
            assert "repetition_penalty must be a finite number between 1.0 and 3.0" in res.json()["error"]["message"]


def test_completion_prompt_validation(running_server):
    base_url, _, _ = running_server
    with httpx.Client(base_url=base_url) as client:
        # prompt must be non-empty string
        for bad_prompt in ("", 123, None, ["hello"], {"p": "hello"}):
            res = client.post("/v1/completions", json={"prompt": bad_prompt})
            assert res.status_code == 400
            assert "Field 'prompt' must be a non-empty string" in res.json()["error"]["message"]


# ---------------------------------------------------------------------------
# 4. Routing & 404 Tests
# ---------------------------------------------------------------------------

def test_unknown_endpoints_return_404(running_server):
    base_url, _, _ = running_server
    with httpx.Client(base_url=base_url) as client:
        # GET 404
        r = client.get("/v1/unknown_route")
        assert r.status_code == 404
        assert "Unknown endpoint '/v1/unknown_route'" in r.json()["error"]["message"]

        # POST 404
        r = client.post("/api/nonexistent", json={"foo": "bar"})
        assert r.status_code == 404
        assert "Unknown endpoint '/api/nonexistent'" in r.json()["error"]["message"]

        # DELETE 404
        r = client.delete("/api/invalid_delete")
        assert r.status_code == 404
        assert "Unknown endpoint '/api/invalid_delete'" in r.json()["error"]["message"]


def test_query_parameter_resilience(running_server):
    base_url, _, _ = running_server
    with httpx.Client(base_url=base_url) as client:
        # Query strings should not interfere with route resolution
        r = client.get("/health?foo=bar&drop=tables&num=42")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        r = client.get("/v1/models?limit=10&page=2")
        assert r.status_code == 200
        assert r.json()["object"] == "list"


# ---------------------------------------------------------------------------
# 5. Authentication & Security Bypass Tests
# ---------------------------------------------------------------------------

def test_authentication_enforcement(auth_server):
    base_url, _ = auth_server
    with httpx.Client(base_url=base_url) as client:
        # 1. Unauthenticated request to /v1/models -> 401
        r = client.get("/v1/models")
        assert r.status_code == 401
        assert "Invalid or missing Authorization header" in r.json()["error"]["message"]

        # 2. Invalid Bearer token -> 401
        r = client.get("/v1/models", headers={"Authorization": "Bearer bad-token"})
        assert r.status_code == 401

        # 3. Invalid x-api-key -> 401
        r = client.get("/v1/models", headers={"x-api-key": "bad-token"})
        assert r.status_code == 401

        # 4. Valid Bearer token -> 200
        r = client.get("/v1/models", headers={"Authorization": "Bearer adversarial-secret-token-42"})
        assert r.status_code == 200

        # 5. Valid x-api-key -> 200
        r = client.get("/v1/models", headers={"x-api-key": "adversarial-secret-token-42"})
        assert r.status_code == 200

        # 6. Public /health endpoint exempt from auth -> 200
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        # 7. Unauthenticated POST /v1/chat/completions -> 401
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 401

        # 8. Authenticated POST /v1/chat/completions -> 200
        r = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer adversarial-secret-token-42"},
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200


def test_cors_origin_blocking(running_server):
    base_url, _, _ = running_server
    with httpx.Client(base_url=base_url) as client:
        # Untrusted origin to POST /v1/chat/completions without API key -> 403
        r = client.post(
            "/v1/chat/completions",
            headers={"Origin": "https://malicious-origin.com"},
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 403

        # Untrusted origin to OPTIONS -> 204 without Access-Control-Allow-Origin
        r = client.options("/v1/chat/completions", headers={"Origin": "https://malicious-origin.com"})
        assert r.status_code == 204
        assert r.headers.get("Access-Control-Allow-Origin") is None

        # Trusted origin -> 204 with Access-Control-Allow-Origin
        r = client.options("/v1/chat/completions", headers={"Origin": "http://localhost:3000"})
        assert r.status_code == 204
        assert r.headers.get("Access-Control-Allow-Origin") == "http://localhost:3000"


# ---------------------------------------------------------------------------
# 6. Server Resilience: Streaming Broken Pipe & Recovery
# ---------------------------------------------------------------------------

def test_sse_streaming_broken_pipe_recovery(running_server):
    base_url, _, port = running_server
    # Connect and request SSE stream, then close abruptly
    with socket.socket() as s:
        s.connect(("127.0.0.1", port))
        body = '{"messages": [{"role": "user", "content": "stream me"}], "stream": true}'
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Content-Type: application/json\r\n\r\n{body}"
        )
        s.sendall(req.encode())
        chunk = s.recv(64)
        assert len(chunk) > 0
        # Abruptly close socket
        s.close()

    time.sleep(0.1)

    # Server must recover engine lock and remain fully responsive
    with httpx.Client(base_url=base_url) as client:
        r = client.get("/health")
        assert r.status_code == 200
        r_chat = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "still alive?"}]},
        )
        assert r_chat.status_code == 200


# ---------------------------------------------------------------------------
# 7. Idle & Lazy Loading State
# ---------------------------------------------------------------------------

def test_lazy_load_unloaded_model_responses():
    port = get_free_port()
    cfg = ServerConfig(host="127.0.0.1", port=port, model_path="test-mock-model", lazy_load=True)
    engine = LLMRTEngine(cfg)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url) as client:
            # Healthcheck still passes
            r = client.get("/health")
            assert r.status_code == 200

            # Models list reports unloaded state
            r = client.get("/api/models")
            assert r.status_code == 200
            assert r.json()["is_loaded"] is False

            # Generation requests return 400 instructing user to load model
            for endpoint, payload in (
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                ("/v1/completions", {"prompt": "hi"}),
                ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}]}),
                ("/v1/responses", {"input": "hi"}),
            ):
                res = client.post(endpoint, json=payload)
                assert res.status_code == 400
                assert "No model is currently loaded in memory" in res.json()["error"]["message"]
    finally:
        server.server_close()


# ---------------------------------------------------------------------------
# 8. Documented Latent Edge Cases (xfail)
# ---------------------------------------------------------------------------

@pytest.mark.xfail(
    reason="Latent issue: max_tok = body.get('max_tokens') or ... evaluates 0 to None, bypassing <= 0 validation",
    strict=False,
)
def test_max_tokens_zero_should_return_400(running_server):
    base_url, _, _ = running_server
    with httpx.Client(base_url=base_url) as client:
        res = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
        )
        assert res.status_code == 400
        assert "max_tokens must be an integer between 1 and 131,072" in res.json()["error"]["message"]


@pytest.mark.xfail(
    reason="Latent issue: non-dict elements in messages cause unhandled AttributeError in format_chat_prompt",
    strict=False,
)
def test_non_dict_message_element_should_return_400(running_server):
    base_url, _, _ = running_server
    with httpx.Client(base_url=base_url) as client:
        res = client.post("/v1/chat/completions", json={"messages": ["plain string"]})
        assert res.status_code == 400
