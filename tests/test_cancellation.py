"""Tests for early cancellation on client disconnect."""
from __future__ import annotations

import json
import socket
import threading
import time
from typing import Generator

import pytest

from llmrt.server.app import LLMRTEngine, ServerConfig, create_server


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SlowInstrumentedMockLM:
    """Mock LM that counts how many tokens it actually generates before being stopped."""

    def __init__(self, total_tokens: int = 50, delay: float = 0.05) -> None:
        self.total_tokens = total_tokens
        self.delay = delay
        self.yield_count = 0
        self.stopped_early = False
        self.tokenizer = None
        self.multi_layer_decoder = None

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        **kwargs,
    ) -> Generator[str, None, None]:
        self.yield_count = 0
        self.stopped_early = False
        try:
            for i in range(max_new_tokens):
                time.sleep(self.delay)
                self.yield_count += 1
                yield f" token_{i}"
        finally:
            if self.yield_count < max_new_tokens:
                self.stopped_early = True


@pytest.fixture
def slow_server():
    port = get_free_port()
    cfg = ServerConfig(host="127.0.0.1", port=port, model_path="slow-mock-model")
    mock_lm = SlowInstrumentedMockLM(total_tokens=50, delay=0.03)
    engine = LLMRTEngine(cfg, model=mock_lm)
    server = create_server(cfg, engine=engine)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)
    yield port, mock_lm
    server.shutdown()
    server.server_close()


def wait_for_stop(mock_lm, timeout: float = 1.0) -> None:
    t0 = time.time()
    while not mock_lm.stopped_early and time.time() - t0 < timeout:
        time.sleep(0.03)


def test_chat_completions_early_cancellation_on_disconnect(slow_server):
    port, mock_lm = slow_server
    body = json.dumps({"messages": [{"role": "user", "content": "hello"}], "stream": True, "max_tokens": 40})
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Content-Type: application/json\r\n\r\n{body}"
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect(("127.0.0.1", port))
        s.sendall(req.encode("utf-8"))
        data = s.recv(128)
        assert len(data) > 0
        s.close()

    wait_for_stop(mock_lm)

    # Either generation was aborted before starting (yield_count == 0)
    # or stopped early mid-stream without generating all tokens
    assert mock_lm.yield_count == 0 or mock_lm.stopped_early is True
    assert mock_lm.yield_count < 15, f"Expected yield_count < 15, got {mock_lm.yield_count}"


def test_anthropic_messages_early_cancellation_on_disconnect(slow_server):
    port, mock_lm = slow_server
    body = json.dumps({"messages": [{"role": "user", "content": "hi claude"}], "stream": True, "max_tokens": 40})
    req = (
        f"POST /v1/messages HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Content-Type: application/json\r\n\r\n{body}"
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect(("127.0.0.1", port))
        s.sendall(req.encode("utf-8"))
        data = s.recv(128)
        assert len(data) > 0
        s.close()

    wait_for_stop(mock_lm)

    # Either generation was aborted before starting (yield_count == 0)
    # or stopped early mid-stream without generating all tokens
    assert mock_lm.yield_count == 0 or mock_lm.stopped_early is True
    assert mock_lm.yield_count < 15, f"Expected yield_count < 15, got {mock_lm.yield_count}"


def test_codex_responses_early_cancellation_on_disconnect(slow_server):
    port, mock_lm = slow_server
    body = json.dumps({"input": "implement feature", "stream": True, "max_output_tokens": 40})
    req = (
        f"POST /v1/responses HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Content-Type: application/json\r\n\r\n{body}"
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect(("127.0.0.1", port))
        s.sendall(req.encode("utf-8"))
        data = s.recv(128)
        assert len(data) > 0
        s.close()

    wait_for_stop(mock_lm)

    # Either generation was aborted before starting (yield_count == 0)
    # or stopped early mid-stream without generating all tokens
    assert mock_lm.yield_count == 0 or mock_lm.stopped_early is True
    assert mock_lm.yield_count < 15, f"Expected yield_count < 15, got {mock_lm.yield_count}"
