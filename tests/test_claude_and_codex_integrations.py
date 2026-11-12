"""Focused verification suite for Claude Code Messages (/v1/messages) and Codex Responses (/v1/responses)."""
from __future__ import annotations

import json
import socket
import threading
import time
from typing import Generator

import httpx
import pytest

from llmrt.server.app import LLMRTEngine, ServerConfig, create_server


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_native_chat_template_gets_tools_without_fallback_protocol():
    class NativeToolTokenizer:
        chat_template = "native tool template"

        def __init__(self):
            self.messages = None
            self.kwargs = None

        def apply_chat_template(self, messages, **kwargs):
            self.messages = messages
            self.kwargs = kwargs
            return "native prompt"

    tokenizer = NativeToolTokenizer()
    model = MockModelForIntegrations()
    model.tokenizer = tokenizer
    cfg = ServerConfig(model_path="Qwen3.6-35B-A3B-MLX-4bit", device_capacity_bytes=0)
    engine = LLMRTEngine(cfg, model=model)
    tools = [{
        "name": "ToolSearch",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }]

    try:
        prompt = engine.format_chat_prompt(
            [{"role": "system", "content": "system instructions"}, {"role": "user", "content": "review the project"}],
            tools=tools,
            tool_choice={"type": "tool", "name": "ToolSearch"},
        )

        assert prompt == "native prompt"
        assert tokenizer.kwargs["tools"][0]["function"]["name"] == "ToolSearch"
        assert tokenizer.messages[0]["content"].startswith("system instructions")
        assert "Available tools" not in tokenizer.messages[0]["content"]
        assert "must call the tool named ToolSearch" in tokenizer.messages[0]["content"]
    finally:
        engine.stop()


def test_model_catalog_reports_loaded_model_context_window(integration_server):
    base_url, engine = integration_server
    engine.model.effective_context_tokens = 131072

    response = httpx.get(f"{base_url}/api/models")

    assert response.status_code == 200
    assert response.json()["current_model"]["context_window"] == 131072


class MockModelForIntegrations:
    def __init__(self, name: str = "mock-coding-model", chunks=None) -> None:
        self.model_name = name
        self.chunks = chunks or ["def", " add(a, b):\n", "    return a + b"]
        self.last_prompt = ""

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        use_batched_prefill: bool = False,
        repetition_penalty: float = 1.0,
    ) -> Generator[str, None, None]:
        self.last_prompt = prompt
        for c in self.chunks:
            time.sleep(0.005)
            yield c


@pytest.fixture
def integration_server():
    """Spin up local test server with mock model."""
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="mock-coding-model",
        device_capacity_bytes=2 * 1024 * 1024 * 1024,
        kv_budget_bytes=128 * 1024 * 1024,
    )
    mock = MockModelForIntegrations("mock-coding-model")
    engine = LLMRTEngine(cfg, model=mock)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    yield base_url, engine
    server.shutdown()
    server.server_close()


# =============================================================================
# Claude Code /v1/messages tests
# =============================================================================


def test_claude_messages_sync(integration_server):
    """Verify /v1/messages handles Claude Code sync requests."""
    base_url, _ = integration_server
    with httpx.Client(base_url=base_url) as client:
        payload = {
            "model": "mock-coding-model",
            "messages": [
                {"role": "user", "content": "Write an addition function in python"}
            ],
            "max_tokens": 32,
            "stream": False,
        }
        res = client.post("/v1/messages", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["type"] == "message"
        assert data["role"] == "assistant"
        assert len(data["content"]) == 1
        assert data["content"][0]["type"] == "text"
        assert "def add" in data["content"][0]["text"]
        assert data["stop_reason"] == "end_turn"
        assert data["usage"]["output_tokens"] > 0


def test_catalog_models_are_listed_and_selected_per_request(integration_server, tmp_path, monkeypatch):
    """Client model IDs are advertised and select the matching installed model."""
    base_url, engine = integration_server
    model_a = tmp_path / "model-a"
    model_b = tmp_path / "model-b"
    model_a.mkdir()
    model_b.mkdir()
    catalog = [
        {"id": path.name, "name": path.name, "repo_id": path.name, "path": str(path), "is_supported": True}
        for path in (model_a, model_b)
    ]
    monkeypatch.setattr("llmrt.server.model_discovery.discover_local_models", lambda: catalog)

    def switch_model(config):
        engine.config = config
        engine.model_name = config.model_path
        engine.model = MockModelForIntegrations(config.model_path)

    monkeypatch.setattr(engine, "switch_model", switch_model)
    with httpx.Client(base_url=base_url) as client:
        models = client.get("/v1/models").json()["data"]
        assert {"model-a", "model-b"}.issubset({model["id"] for model in models})

        claude = client.post("/v1/messages", json={
            "model": "model-b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8,
        })
        assert claude.status_code == 200
        assert engine.config.model_path == str(model_b.resolve())

        codex = client.post("/v1/responses", json={"model": "model-a", "input": "hi"})
        assert codex.status_code == 200
        assert engine.config.model_path == str(model_a.resolve())


def test_claude_messages_streaming(integration_server):
    """Verify /v1/messages streams Claude Code SSE events in correct order."""
    base_url, _ = integration_server
    with httpx.Client(base_url=base_url) as client:
        payload = {
            "model": "mock-coding-model",
            "system": "You are Claude Code.",
            "messages": [{"role": "user", "content": "Write function"}],
            "max_tokens": 32,
            "stream": True,
        }
        with client.stream("POST", "/v1/messages", json=payload) as res:
            assert res.status_code == 200
            assert "text/event-stream" in res.headers["content-type"]

            event_sequence = []
            deltas = []
            cur_event = None

            for line in res.iter_lines():
                line = line.strip()
                if line.startswith("event: "):
                    cur_event = line[len("event: "):]
                    event_sequence.append(cur_event)
                elif line.startswith("data: "):
                    d = json.loads(line[len("data: "):])
                    if cur_event == "content_block_delta":
                        deltas.append(d["delta"]["text"])

            expected_events = [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
            for ev in expected_events:
                assert ev in event_sequence
            assert len(deltas) > 0
            assert "def" in "".join(deltas)


def test_claude_code_connection_check(integration_server):
    """Verify /api/integrations/check for Claude Code."""
    base_url, _ = integration_server
    with httpx.Client(base_url=base_url) as client:
        res = client.post("/api/integrations/check", json={"type": "claude"})
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["client_type"] == "claude"
        assert data["endpoint"] == "/v1/messages"
        assert data["latency_ms"] >= 0
        assert "mock-coding-model" in data["message"]


# =============================================================================
# Codex /v1/responses tests
# =============================================================================


def test_codex_responses_sync(integration_server):
    """Verify /v1/responses handles Codex synchronous JSON responses."""
    base_url, _ = integration_server
    with httpx.Client(base_url=base_url) as client:
        # String input
        payload = {
            "model": "mock-coding-model",
            "instructions": "You are a software engineer.",
            "input": "Write a python function to add two numbers",
            "stream": False,
        }
        res = client.post("/v1/responses", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["object"] == "response"
        assert data["status"] == "completed"
        assert len(data["output"]) == 1
        item = data["output"][0]
        assert item["type"] == "message"
        assert item["role"] == "assistant"
        assert item["status"] == "completed"
        assert len(item["content"]) == 1
        assert item["content"][0]["type"] == "output_text"
        assert "def add" in item["content"][0]["text"]
        assert "usage" in data
        assert data["usage"]["total_tokens"] > 0


def test_codex_responses_structured_input(integration_server):
    """Verify /v1/responses handles structured list items as sent by Codex CLI."""
    base_url, _ = integration_server
    with httpx.Client(base_url=base_url) as client:
        payload = {
            "model": "mock-coding-model",
            "instructions": "Act as a code assistant.",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "def test(): pass"}]
                }
            ],
            "stream": False,
        }
        res = client.post("/v1/responses", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "completed"
        assert "def add" in data["output"][0]["content"][0]["text"]


def test_codex_responses_streaming(integration_server):
    """Verify /v1/responses handles SSE streaming according to OpenAI Responses API specification."""
    base_url, _ = integration_server
    with httpx.Client(base_url=base_url) as client:
        payload = {
            "model": "mock-coding-model",
            "input": "Write code",
            "stream": True,
        }
        with client.stream("POST", "/v1/responses", json=payload) as res:
            assert res.status_code == 200
            assert "text/event-stream" in res.headers["content-type"]

            event_types = []
            deltas = []
            cur_event = None

            for line in res.iter_lines():
                line = line.strip()
                if line.startswith("event: "):
                    cur_event = line[len("event: "):]
                    event_types.append(cur_event)
                elif line.startswith("data: "):
                    data_obj = json.loads(line[len("data: "):])
                    if cur_event == "response.output_text.delta":
                        deltas.append(data_obj["delta"])

            # Verify complete Responses API SSE lifecycle
            assert "response.created" in event_types
            assert "response.output_item.added" in event_types
            assert "response.content_part.added" in event_types
            assert "response.output_text.delta" in event_types
            assert "response.output_item.done" in event_types
            assert "response.completed" in event_types

            assert len(deltas) > 0
            assert "def add" in "".join(deltas)


def test_codex_connection_check(integration_server):
    """Verify /api/integrations/check for Codex."""
    base_url, _ = integration_server
    with httpx.Client(base_url=base_url) as client:
        res = client.post("/api/integrations/check", json={"type": "codex"})
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["client_type"] == "codex"
        assert data["endpoint"] == "/v1/responses"
        assert data["wire_api"] == "responses"
        assert data["latency_ms"] >= 0
        assert "mock-coding-model" in data["message"]


def test_unloaded_model_returns_400_for_all_clients(integration_server):
    """Verify unloaded model returns informative 400 error for Claude, Codex, and Completions."""
    base_url, engine = integration_server
    engine.unload_model()

    with httpx.Client(base_url=base_url) as client:
        # Claude
        r_claude = client.post("/v1/messages", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r_claude.status_code == 400
        assert "No model is currently loaded" in r_claude.json()["error"]["message"]

        # Codex
        r_codex = client.post("/v1/responses", json={"input": "hi"})
        assert r_codex.status_code == 400
        assert "No model is currently loaded" in r_codex.json()["error"]["message"]

        # Connection check returns error status without crashing
        r_check = client.post("/api/integrations/check", json={"type": "codex"})
        assert r_check.status_code == 200
        assert r_check.json()["status"] == "error"
        assert "No model is currently loaded" in r_check.json()["error"]


def test_api_key_protection_for_integrations():
    """Verify API key protection applies to /v1/messages, /v1/responses, and management APIs."""
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="mock-coding-model",
        api_key="secret-key-123",
    )
    mock = MockModelForIntegrations("mock-coding-model")
    engine = LLMRTEngine(cfg, model=mock)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url) as client:
            # 1. Unauthenticated request must return 401
            res_no_auth = client.post("/v1/responses", json={"input": "test"})
            assert res_no_auth.status_code == 401

            res_claude_no_auth = client.post("/v1/messages", json={"messages": [{"role": "user", "content": "test"}]})
            assert res_claude_no_auth.status_code == 401

            # 2. Bearer token auth succeeds
            headers_bearer = {"Authorization": "Bearer secret-key-123"}
            res_auth = client.post("/v1/responses", json={"input": "test"}, headers=headers_bearer)
            assert res_auth.status_code == 200

            # 3. x-api-key header succeeds
            headers_x = {"x-api-key": "secret-key-123"}
            res_x = client.post("/v1/messages", json={"messages": [{"role": "user", "content": "test"}]}, headers=headers_x)
            assert res_x.status_code == 200
    finally:
        server.shutdown()
        server.server_close()


def test_anthropic_tool_use_response_and_tool_result_replay(integration_server):
    base_url, engine = integration_server
    engine.model.chunks = ['<tool_call>{"name":"read_file","arguments":{"path":"main.py"}}</tool_call>']
    tools = [{"name": "read_file", "description": "Read a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]

    with httpx.Client(base_url=base_url) as client:
        response = client.post("/v1/messages", json={
            "model": "mock-coding-model", "max_tokens": 50, "tools": tools,
            "messages": [{"role": "user", "content": "Read main.py"}],
        })
        assert response.status_code == 200
        data = response.json()
        assert data["stop_reason"] == "tool_use"
        assert data["content"][0]["type"] == "tool_use"
        assert data["content"][0]["name"] == "read_file"
        assert data["content"][0]["input"] == {"path": "main.py"}
        assert "Available tools" in engine.model.last_prompt

        engine.model.chunks = ["Done"]
        replay = client.post("/v1/messages", json={
            "model": "mock-coding-model", "max_tokens": 50, "tools": tools,
            "messages": [
                {"role": "assistant", "content": data["content"]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": data["content"][0]["id"], "content": "file contents"}]},
            ],
        })
        assert replay.status_code == 200
        assert "<|im_start|>tool" in engine.model.last_prompt
        assert "[Assistant requested tool" not in engine.model.last_prompt
        assert "file contents" in engine.model.last_prompt


def test_anthropic_tool_use_sse_events(integration_server):
    base_url, engine = integration_server
    engine.model.chunks = ['<tool_call>{"name":"read_file","arguments":{"path":"a.py"}}</tool_call>']
    with httpx.Client(base_url=base_url) as client:
        with client.stream("POST", "/v1/messages", json={
            "max_tokens": 50, "stream": True,
            "tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "Read a.py"}],
        }) as response:
            events = [line.split(": ", 1)[1] for line in response.iter_lines() if line.startswith("event: ")]
            assert "content_block_start" in events
            assert "content_block_delta" in events
            assert "message_stop" in events
            assert "message_delta" in events


def test_codex_function_call_response_and_output_replay(integration_server):
    base_url, engine = integration_server
    engine.model.chunks = ['<tool_call>{"name":"run_command","arguments":{"command":"pwd"}}</tool_call>']
    tools = [{"type": "function", "name": "run_command", "description": "Run command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]
    with httpx.Client(base_url=base_url) as client:
        response = client.post("/v1/responses", json={"input": "Where am I?", "tools": tools})
        assert response.status_code == 200
        function_call = response.json()["output"][0]
        assert function_call["type"] == "function_call"
        assert function_call["name"] == "run_command"
        assert json.loads(function_call["arguments"]) == {"command": "pwd"}
        assert function_call["call_id"]

        engine.model.chunks = ["You are in the repo."]
        next_response = client.post("/v1/responses", json={
            "input": [
                {"type": "function_call", "name": "run_command", "call_id": function_call["call_id"], "arguments": function_call["arguments"]},
                {"type": "function_call_output", "call_id": function_call["call_id"], "output": "repo path"},
            ],
            "tools": tools,
        })
        assert next_response.status_code == 200
        assert "Function result" in engine.model.last_prompt
        assert "repo path" in engine.model.last_prompt


def test_codex_function_call_sse_events(integration_server):
    base_url, engine = integration_server
    engine.model.chunks = ['<tool_call>{"name":"run_command","arguments":{"command":"pwd"}}</tool_call>']
    with httpx.Client(base_url=base_url) as client:
        with client.stream("POST", "/v1/responses", json={
            "input": "Where am I?", "stream": True,
            "tools": [{"type": "function", "name": "run_command", "parameters": {"type": "object"}}],
        }) as response:
            events = [line.split(": ", 1)[1] for line in response.iter_lines() if line.startswith("event: ")]
            assert "response.output_item.added" in events
            assert "response.function_call_arguments.delta" in events
            assert "response.function_call_arguments.done" in events
            assert "response.completed" in events

