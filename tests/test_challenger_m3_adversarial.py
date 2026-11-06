"""Empirical Adversarial Stress Tests for Milestone 3.

Adversarial Challenger Suite:
1. Adversarial Path Traversal Exploits (Hugging Face repo download, destination containment, model loading).
2. Latent Server Disconnect Bug on Empty JSON Payload ({}) in /api/hf/download and /api/models/load.
3. Adversarial CORS & Origin Spoofing (malicious domains, subdomains, null origin, preflight blocking, POST blocking).
4. Adversarial API Key Authorization & Bypass Attempts (across ALL endpoints, malformed headers, prefix collisions).
5. Telemetry Headers under Adversarial Inputs & Edge Cases (sub-threshold, massive prompts, UTF-8 emojis, invariants).
6. Prefix Telemetry Protocol Symmetry (OpenAI /v1/chat/completions, Claude /v1/messages, Codex /v1/responses - sync & stream).
7. Multi-Turn Claude Code Extended Dialogue & Tool Replay (multi-turn monotonic prefix hit growth, tool_use/tool_result).
8. Multi-Turn Codex Extended Session & Function Calling (structured input, function_call/function_call_output, SSE lifecycle).
9. Real Model Multi-Turn Prefix Telemetry (SmolLM2-135M real weights verification).
"""
from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
import time
from typing import Any, Generator

import httpx
import pytest

from llmrt.models.hf_downloader import HFDownloadManager
from llmrt.execution.prefix_cache import PromptPrefixCache
from llmrt.server.app import LLMRTEngine, ServerConfig, create_server


SMOLLM_PATH = Path("models/SmolLM2-135M")


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MockPrefixModelForM3:
    """Mock model with tokenizer and PromptPrefixCache for deterministic telemetry testing."""

    def __init__(self, name: str = "mock-prefix-m3", chunks=None) -> None:
        self.model_name = name
        self.chunks = chunks or ["Hello", " world", " from", " local-llm-runtime!"]
        self.last_prompt = ""
        self.prefix_cache = PromptPrefixCache(max_tokens=4096, min_reuse_tokens=16)
        self.tokenizer = self
        self.last_prefix_hit_tokens = 0
        self.last_prefix_prefilled_tokens = 0
        self.last_prefix_hit_ratio = 0.0

    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        tokens = [ord(c) for c in text]
        if add_bos:
            tokens = [1] + tokens
        return tokens

    def decode(self, tokens: list[int], skip_special: bool = False) -> str:
        return "".join(chr(t) for t in tokens if t > 1)

    def generate_stream(
        self,
        prompt: str | list[int],
        max_new_tokens: int = 16,
        use_batched_prefill: bool = False,
        repetition_penalty: float = 1.0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        use_prefix_cache: bool = True,
    ) -> Generator[str, None, None]:
        if isinstance(prompt, str):
            self.last_prompt = prompt
            prompt_ids = self.encode(prompt)
        else:
            prompt_ids = list(prompt)
            self.last_prompt = self.decode(prompt_ids)

        N = len(prompt_ids)
        P = self.prefix_cache.match_prefix(prompt_ids) if use_prefix_cache else 0

        if P >= self.prefix_cache.min_reuse_tokens:
            capped_p = min(P, N - 1)
            self.last_prefix_hit_tokens = capped_p
            self.last_prefix_prefilled_tokens = N - capped_p
            self.last_prefix_hit_ratio = capped_p / N
        else:
            self.last_prefix_hit_tokens = 0
            self.last_prefix_prefilled_tokens = N
            self.last_prefix_hit_ratio = 0.0

        gen_tokens = [ord(c) for c in " ok"]
        self.prefix_cache.update(prompt_ids, gen_tokens)

        for c in self.chunks:
            time.sleep(0.002)
            yield c

    @property
    def memory_stats(self):
        return {"kv_resident_bytes": 1024 * 1024 * 4, "kv_pending_evict_bytes": 0}

    @property
    def kv_stats(self):
        return {"kv_resident_bytes": 1024 * 1024 * 4, "kv_budget_bytes": 1024 * 1024 * 64, "kv_tokens_cached": 32}


@pytest.fixture
def m3_server():
    """Spin up local test server with MockPrefixModelForM3."""
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="mock-prefix-m3",
        device_capacity_bytes=1024 * 1024 * 1024,
        kv_budget_bytes=64 * 1024 * 1024,
    )
    mock = MockPrefixModelForM3()
    engine = LLMRTEngine(cfg, model=mock)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    yield base_url, engine
    server.shutdown()
    server.server_close()


# ==============================================================================
# 1. Adversarial Path Traversal Exploits
# ==============================================================================


def test_adversarial_path_traversal_hf_repo_ids(tmp_path: Path):
    """Verify HFDownloadManager rejects sophisticated traversal attacks."""
    evil_repo_ids = [
        "../../etc/passwd",
        "..%2f..%2fetc%2fpasswd",
        "%2e%2e%2f%2e%2e%2froot",
        "..\\..\\windows\\system32",
        "....//....//etc/shadow",
        "legit_owner/../../evil",
        "legit/model\x00extra",
        "org/model; reboot",
        "org/model | cat /etc/passwd",
        "org/model & ping 8.8.8.8",
        "/etc/cron.d/job",
        "C:\\Windows\\System32",
        "owner/model/subpath/extra/nested",
        "..\u2024\u2024/evil",
        "..",
        ".",
        "   ",
        "",
    ]
    for bad_id in evil_repo_ids:
        assert not HFDownloadManager.is_valid_repo_id(bad_id), f"Should reject bad repo_id: {bad_id!r}"
        with pytest.raises(ValueError):
            HFDownloadManager.resolve_destination(bad_id, custom_dest=tmp_path)


def test_adversarial_hf_download_endpoint_and_destination_containment(m3_server):
    """Verify /api/hf/download rejects traversal and destination escapes via HTTP."""
    base_url, _ = m3_server
    with httpx.Client(base_url=base_url) as client:
        # 1. Path traversal in repo_id
        for bad_repo in ("../../etc/passwd", "legit/../../evil", "org/model;cat /etc/passwd"):
            res = client.post("/api/hf/download", json={"repo_id": bad_repo})
            assert res.status_code == 400
            assert "Invalid or unsafe 'repo_id'" in res.json()["error"]["message"]

        # 2. Destination targeting root sensitive directories
        for bad_dest in ("/", "/etc", "/private/etc", "/bin", "/System", "/usr"):
            res = client.post("/api/hf/download", json={"repo_id": "valid/model", "dest_dir": bad_dest})
            assert res.status_code == 400
            assert "root system directory" in res.json()["error"]["message"]

        # 3. Missing repo_id with non-empty payload
        res_empty = client.post("/api/hf/download", json={"dest_dir": "/tmp/custom"})
        assert res_empty.status_code == 400
        assert "Missing 'repo_id'" in res_empty.json()["error"]["message"]


def test_adversarial_model_load_nonexistent_or_file(m3_server):
    """Verify /api/models/load rejects non-existent paths and files gracefully without crashing."""
    base_url, engine = m3_server
    initial_model = engine.model_name
    with httpx.Client(base_url=base_url) as client:
        # Non-existent directory returns 400
        res1 = client.post("/api/models/load", json={"model_path": "/path/to/nonexistent/model"})
        assert res1.status_code == 400
        assert "not found" in res1.json()["error"]["message"]
        assert engine.model_name == initial_model

        # Loading /etc/passwd fails during model config inspection and returns 500 error cleanly
        res2 = client.post("/api/models/load", json={"model_path": "/etc/passwd"})
        assert res2.status_code in (400, 500)
        assert engine.model_name == initial_model


# ==============================================================================
# 2. Latent Server Disconnect Bug on Empty JSON Payload ({})
# ==============================================================================


def test_latent_empty_json_body_connection_handling(m3_server):
    """Empirically characterize server behavior when receiving empty JSON object '{}'.

    In src/llmrt/server/routes/management.py lines 54 and 603:
    'if not body: return' treats empty dict {} as falsy, exiting without sending
    an HTTP status or response headers. This causes client RemoteProtocolError.
    """
    base_url, _ = m3_server
    with httpx.Client(base_url=base_url) as client:
        # On /v1/chat/completions, empty object is handled cleanly by validation (400)
        res_chat = client.post("/v1/chat/completions", json={})
        assert res_chat.status_code == 400
        assert "Field 'messages' must be a non-empty list" in res_chat.json()["error"]["message"]

        # On /api/hf/download, empty object drops connection due to 'if not body: return'
        with pytest.raises(httpx.RemoteProtocolError):
            client.post("/api/hf/download", json={})

        # On /api/models/load, empty object drops connection due to 'if not body: return'
        with pytest.raises(httpx.RemoteProtocolError):
            client.post("/api/models/load", json={})


# ==============================================================================
# 3. Adversarial CORS & Origin Spoofing
# ==============================================================================


def test_adversarial_cors_origin_spoofing(m3_server):
    """Verify malicious and spoofed Origin headers are strictly rejected."""
    base_url, _ = m3_server
    malicious_origins = [
        "https://evil-attacker.com",
        "http://localhost.evil.com",
        "http://evil-localhost:3000",
        "http://127.0.0.1.attacker.com",
        "null",
        "https://attacker.org:8080",
    ]
    protected_endpoints = [
        ("/api/models", "GET"),
        ("/api/settings", "GET"),
        ("/api/telemetry", "GET"),
        ("/v1/chat/completions", "POST", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/messages", "POST", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/responses", "POST", {"input": "hi"}),
        ("/api/models/load", "POST", {"model_path": "any"}),
    ]

    with httpx.Client(base_url=base_url) as client:
        for origin in malicious_origins:
            # 1. Preflight OPTIONS: must NOT return Access-Control-Allow-Origin
            res_opt = client.options("/api/models", headers={"Origin": origin})
            assert res_opt.status_code == 204
            assert res_opt.headers.get("Access-Control-Allow-Origin") is None, f"Leaked CORS header for {origin}"

            # 2. Endpoints with untrusted Origin must return 403 Forbidden
            for ep_info in protected_endpoints:
                path = ep_info[0]
                method = ep_info[1]
                body = ep_info[2] if len(ep_info) > 2 else None
                if method == "GET":
                    res = client.get(path, headers={"Origin": origin})
                else:
                    res = client.post(path, headers={"Origin": origin}, json=body)
                assert res.status_code == 403, f"Expected 403 for {method} {path} with Origin {origin}, got {res.status_code}"
                assert "Cross-origin requests" in res.json()["error"]["message"]

        # 3. Trusted origins must be permitted
        for trusted in ("http://localhost:3000", "http://127.0.0.1:8080"):
            res_trusted_opt = client.options("/api/models", headers={"Origin": trusted})
            assert res_trusted_opt.status_code == 204
            assert res_trusted_opt.headers.get("Access-Control-Allow-Origin") == trusted


# ==============================================================================
# 4. Adversarial API Key Authorization & Bypass Attempts
# ==============================================================================


def test_adversarial_api_key_auth_coverage():
    """Verify API key protection covers all routes and resists malformed headers and bypasses."""
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="mock-prefix-m3",
        api_key="correct-horse-battery-staple",
    )
    mock = MockPrefixModelForM3()
    engine = LLMRTEngine(cfg, model=mock)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url) as client:
            # 1. Unauthenticated endpoints list: /health and UI
            assert client.get("/health").status_code == 200
            assert client.get("/").status_code == 200
            assert client.get("/ui").status_code == 200

            # 2. List of endpoints that MUST require authentication
            routes_to_test = [
                ("GET", "/v1/models", None),
                ("GET", "/api/models", None),
                ("GET", "/api/settings", None),
                ("GET", "/api/telemetry", None),
                ("GET", "/api/hf/recommended", None),
                ("GET", "/api/hf/status", None),
                ("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "test"}]}),
                ("POST", "/v1/completions", {"prompt": "test"}),
                ("POST", "/v1/messages", {"messages": [{"role": "user", "content": "test"}]}),
                ("POST", "/v1/responses", {"input": "test"}),
                ("POST", "/api/models/load", {"model_path": "test"}),
                ("POST", "/api/models/unload", {}),
                ("POST", "/api/benchmark/run", {"prompt": "test", "max_tokens": 10}),
                ("POST", "/api/hf/download", {"repo_id": "test/model"}),
                ("POST", "/api/integrations/check", {"type": "claude"}),
            ]

            # 3. Verify missing auth -> 401
            for method, path, body in routes_to_test:
                res = client.request(method, path, json=body)
                assert res.status_code == 401, f"Expected 401 for unauthenticated {method} {path}, got {res.status_code}"

            # 4. Adversarial invalid auth headers
            bad_auth_headers = [
                {"Authorization": ""},
                {"Authorization": "Bearer"},
                {"Authorization": "Bearer wrong-key"},
                {"Authorization": "Bearer correct-horse-battery-staple-extra"},
                {"Authorization": "bearer correct-horse-battery-staple"},
                {"Authorization": "Basic Y29ycmVjdDphdXRo"},
                {"x-api-key": "wrong-key"},
                {"x-api-key": ""},
                {"x-api-key": "correct-horse-battery-staple-prefix"},
            ]
            for bad_hdr in bad_auth_headers:
                res = client.post(
                    "/v1/chat/completions",
                    headers=bad_hdr,
                    json={"messages": [{"role": "user", "content": "test"}]},
                )
                assert res.status_code == 401, f"Expected 401 for header {bad_hdr}, got {res.status_code}"

            # 5. Valid auth headers MUST succeed
            res_bearer = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer correct-horse-battery-staple"},
                json={"messages": [{"role": "user", "content": "test"}]},
            )
            assert res_bearer.status_code == 200

            res_xkey = client.post(
                "/v1/messages",
                headers={"x-api-key": "correct-horse-battery-staple"},
                json={"messages": [{"role": "user", "content": "test"}]},
            )
            assert res_xkey.status_code == 200
    finally:
        server.shutdown()
        server.server_close()


# ==============================================================================
# 5. Telemetry Headers under Adversarial Inputs & Edge Cases
# ==============================================================================


def test_telemetry_headers_adversarial_edge_cases(m3_server):
    """Verify telemetry headers maintain mathematical invariants under adversarial prompt conditions."""
    base_url, engine = m3_server
    with httpx.Client(base_url=base_url) as client:
        # A. Sub-threshold prompt (< 16 tokens): min_reuse_tokens threshold behavior
        # Clear cache first to ensure clean baseline
        engine.model.prefix_cache.clear()
        short_prompt = "Hi"
        res_short = client.post("/v1/chat/completions", json={
            "messages": [
                {"role": "system", "content": "S"},
                {"role": "user", "content": short_prompt},
            ]
        })
        assert res_short.status_code == 200
        assert res_short.headers.get("x-llmrt-prefix-hit-tokens") == "0"
        assert res_short.headers.get("x-llmrt-prefix-hit-ratio") == "0.0000"
        prefilled = int(res_short.headers["x-llmrt-prefix-prefilled-tokens"])
        assert prefilled > 0

        # B. Repetitive long prompt (500 tokens) with unique system prompt
        engine.model.prefix_cache.clear()
        long_base = "Repeat this prompt token sequence for stress testing prefix caching. " * 15
        msgs_turn1 = [
            {"role": "system", "content": "Unique system prompt alpha 1"},
            {"role": "user", "content": long_base + " Turn 1"},
        ]
        res_long1 = client.post("/v1/chat/completions", json={"messages": msgs_turn1})
        assert res_long1.status_code == 200
        assert int(res_long1.headers["x-llmrt-prefix-hit-tokens"]) == 0

        # Follow-up with shared long prefix: Turn 2
        msgs_turn2 = [
            {"role": "system", "content": "Unique system prompt alpha 1"},
            {"role": "user", "content": long_base + " Turn 2"},
        ]
        res_long2 = client.post("/v1/chat/completions", json={"messages": msgs_turn2})
        assert res_long2.status_code == 200
        hit2 = int(res_long2.headers["x-llmrt-prefix-hit-tokens"])
        prefill2 = int(res_long2.headers["x-llmrt-prefix-prefilled-tokens"])
        ratio2 = float(res_long2.headers["x-llmrt-prefix-hit-ratio"])

        assert hit2 > 100, f"Expected substantial prefix hit tokens, got {hit2}"
        assert prefill2 > 0
        assert 0.0 < ratio2 <= 1.0
        # Invariant: hit + prefilled == total prompt tokens
        total = hit2 + prefill2
        assert abs((hit2 / total) - ratio2) < 0.001

        # C. Multi-byte UTF-8 emojis prompt
        engine.model.prefix_cache.clear()
        emoji_prompt = "🚀🔥✨💡 Multi-byte UTF-8 token handling test with emoji chars. " * 8
        res_emoji1 = client.post("/v1/chat/completions", json={
            "messages": [
                {"role": "system", "content": "Unique emoji test 1"},
                {"role": "user", "content": emoji_prompt + "Part 1"},
            ]
        })
        assert res_emoji1.status_code == 200
        assert int(res_emoji1.headers["x-llmrt-prefix-hit-tokens"]) == 0

        res_emoji2 = client.post("/v1/chat/completions", json={
            "messages": [
                {"role": "system", "content": "Unique emoji test 1"},
                {"role": "user", "content": emoji_prompt + "Part 2"},
            ]
        })
        assert res_emoji2.status_code == 200
        assert int(res_emoji2.headers["x-llmrt-prefix-hit-tokens"]) > 0


# ==============================================================================
# 6. Prefix Telemetry Protocol Symmetry (OpenAI, Claude, Codex - Sync & Stream)
# ==============================================================================


def test_prefix_telemetry_protocol_symmetry(m3_server):
    """Verify that OpenAI, Claude Code, and Codex endpoints all report prefix telemetry consistently."""
    base_url, _ = m3_server
    client = httpx.Client(base_url=base_url)

    shared_prefix = "You are an expert system software engineer specializing in LLM runtime architecture. " * 4

    # 1. OpenAI Chat Completions (Sync & Stream)
    r1 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": shared_prefix + "Chat 1"}]})
    assert r1.status_code == 200
    assert "x-llmrt-prefix-hit-tokens" in r1.headers
    assert int(r1.headers["x-llmrt-prefix-hit-tokens"]) == 0

    r2 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": shared_prefix + "Chat 2"}]})
    assert r2.status_code == 200
    assert int(r2.headers["x-llmrt-prefix-hit-tokens"]) > 0

    with client.stream("POST", "/v1/chat/completions", json={"messages": [{"role": "user", "content": shared_prefix + "Chat 3"}], "stream": True}) as r_stream:
        assert r_stream.status_code == 200
        assert "x-llmrt-prefix-hit-tokens" in r_stream.headers
        assert int(r_stream.headers["x-llmrt-prefix-hit-tokens"]) > 0
        list(r_stream.iter_lines())

    # 2. Claude Messages (Sync & Stream)
    rc1 = client.post("/v1/messages", json={"messages": [{"role": "user", "content": shared_prefix + "Claude 1"}]})
    assert rc1.status_code == 200
    assert "x-llmrt-prefix-hit-tokens" in rc1.headers
    assert int(rc1.headers["x-llmrt-prefix-hit-tokens"]) > 0

    with client.stream("POST", "/v1/messages", json={"messages": [{"role": "user", "content": shared_prefix + "Claude 2"}], "stream": True}) as rc_stream:
        assert rc_stream.status_code == 200
        assert "x-llmrt-prefix-hit-tokens" in rc_stream.headers
        assert int(rc_stream.headers["x-llmrt-prefix-hit-tokens"]) > 0
        list(rc_stream.iter_lines())

    # 3. Codex Responses (Sync & Stream)
    rx1 = client.post("/v1/responses", json={"input": shared_prefix + "Codex 1"})
    assert rx1.status_code == 200
    assert "x-llmrt-prefix-hit-tokens" in rx1.headers
    assert int(rx1.headers["x-llmrt-prefix-hit-tokens"]) > 0

    with client.stream("POST", "/v1/responses", json={"input": shared_prefix + "Codex 2", "stream": True}) as rx_stream:
        assert rx_stream.status_code == 200
        assert "x-llmrt-prefix-hit-tokens" in rx_stream.headers
        assert int(rx_stream.headers["x-llmrt-prefix-hit-tokens"]) > 0
        list(rx_stream.iter_lines())


# ==============================================================================
# 7. Multi-Turn Claude Code Extended Dialogue & Tool Replay
# ==============================================================================


def test_multi_turn_claude_extended_dialogue(m3_server):
    """Verify multi-turn Claude Code conversation maintains monotonic prefix hits and handles tool use."""
    base_url, engine = m3_server
    client = httpx.Client(base_url=base_url)

    messages = [
        {"role": "user", "content": "You are assisting with Apple Silicon MLX kernel development. Please summarize unified memory architecture."}
    ]

    # Turn 1
    res1 = client.post("/v1/messages", json={"messages": messages, "max_tokens": 32})
    assert res1.status_code == 200
    hit1 = int(res1.headers["x-llmrt-prefix-hit-tokens"])
    assert hit1 == 0

    asst_text1 = res1.json()["content"][0]["text"]
    messages.append({"role": "assistant", "content": asst_text1})
    messages.append({"role": "user", "content": "What are the latency benefits of zero-copy buffer sharing between CPU and GPU?"})

    # Turn 2
    res2 = client.post("/v1/messages", json={"messages": messages, "max_tokens": 32})
    assert res2.status_code == 200
    hit2 = int(res2.headers["x-llmrt-prefix-hit-tokens"])
    assert hit2 > 0, f"Expected hit > 0 on Turn 2, got {hit2}"

    asst_text2 = res2.json()["content"][0]["text"]
    messages.append({"role": "assistant", "content": asst_text2})
    messages.append({"role": "user", "content": "Now give me an example C++ Metal shading language kernel snippet."})

    # Turn 3
    res3 = client.post("/v1/messages", json={"messages": messages, "max_tokens": 32})
    assert res3.status_code == 200
    hit3 = int(res3.headers["x-llmrt-prefix-hit-tokens"])
    assert hit3 >= hit2, f"Expected monotonic prefix hit growth, got hit3={hit3} < hit2={hit2}"

    # Turn 4: Tool call flow
    engine.model.chunks = ['<tool_call>{"name":"get_memory_status","arguments":{"device":"mps"}}</tool_call>']
    tools = [
        {
            "name": "get_memory_status",
            "description": "Check device memory",
            "input_schema": {"type": "object", "properties": {"device": {"type": "string"}}},
        }
    ]
    messages.append({"role": "user", "content": "Run tool get_memory_status"})
    res_tool = client.post("/v1/messages", json={"messages": messages, "tools": tools, "max_tokens": 50})
    assert res_tool.status_code == 200
    data_tool = res_tool.json()
    assert data_tool["stop_reason"] == "tool_use"
    tool_use_id = data_tool["content"][0]["id"]

    # Replay tool result
    engine.model.chunks = ["Memory status OK. Available: 32GB"]
    messages.append({"role": "assistant", "content": data_tool["content"]})
    messages.append({
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": '{"resident_mb": 1024}'}],
    })
    res_replay = client.post("/v1/messages", json={"messages": messages, "tools": tools, "max_tokens": 50})
    assert res_replay.status_code == 200
    assert "Memory status OK" in res_replay.json()["content"][0]["text"]


# ==============================================================================
# 8. Multi-Turn Codex Extended Session & Function Calling
# ==============================================================================


def test_multi_turn_codex_extended_session(m3_server):
    """Verify multi-turn Codex CLI conversation handles structured input and function calls."""
    base_url, engine = m3_server
    client = httpx.Client(base_url=base_url)

    # Turn 1
    input_history: list[dict[str, Any]] = [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Design a KV cache prefix reuse tree in Python."}],
        }
    ]
    res1 = client.post("/v1/responses", json={"input": input_history, "max_output_tokens": 32})
    assert res1.status_code == 200
    assert res1.json()["status"] == "completed"
    assert int(res1.headers["x-llmrt-prefix-hit-tokens"]) == 0

    asst_text1 = res1.json()["output"][0]["content"][0]["text"]

    # Turn 2: Append assistant reply + new user query
    input_history.append({
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": asst_text1}],
    })
    input_history.append({
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Add LRU eviction when memory exceeds budget."}],
    })

    res2 = client.post("/v1/responses", json={"input": input_history, "max_output_tokens": 32})
    assert res2.status_code == 200
    assert int(res2.headers["x-llmrt-prefix-hit-tokens"]) > 0

    # Turn 3: Codex function calling
    engine.model.chunks = ['<tool_call>{"name":"benchmark_prefix","arguments":{"tokens":1024}}</tool_call>']
    tools = [
        {
            "type": "function",
            "name": "benchmark_prefix",
            "description": "Benchmark prefix cache",
            "parameters": {"type": "object", "properties": {"tokens": {"type": "integer"}}},
        }
    ]
    res3 = client.post("/v1/responses", json={"input": input_history, "tools": tools})
    assert res3.status_code == 200
    fn_item = res3.json()["output"][0]
    assert fn_item["type"] == "function_call"
    assert fn_item["name"] == "benchmark_prefix"
    call_id = fn_item["call_id"]

    # Turn 4: Replay function call output
    engine.model.chunks = ["Benchmark passed with 95% prefix hit ratio."]
    input_history.append(fn_item)
    input_history.append({
        "type": "function_call_output",
        "call_id": call_id,
        "output": '{"hit_ratio": 0.95, "speedup": "3.8x"}',
    })
    res4 = client.post("/v1/responses", json={"input": input_history, "tools": tools})
    assert res4.status_code == 200
    assert "Benchmark passed" in res4.json()["output"][0]["content"][0]["text"]


# ==============================================================================
# 9. Real Model Multi-Turn Prefix Telemetry (SmolLM2-135M)
# ==============================================================================


def test_real_model_smollm2_multi_turn_telemetry():
    """Verify prefix reuse and telemetry headers on real SmolLM2-135M model weights."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path=str(SMOLLM_PATH),
        lazy_load=False,
    )
    server = create_server(cfg)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.5)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url, timeout=30.0) as client:
            prompt_base = "The theory of general relativity describes gravity as the curvature of spacetime. " * 3

            # Turn 1: Cold prompt prefill
            payload1 = {
                "model": "smollm2",
                "messages": [{"role": "user", "content": prompt_base + "What is a geodesic?"}],
                "max_tokens": 16,
            }
            res1 = client.post("/v1/chat/completions", json=payload1)
            assert res1.status_code == 200
            assert "x-llmrt-prefix-hit-tokens" in res1.headers
            assert int(res1.headers["x-llmrt-prefix-hit-tokens"]) == 0
            asst1 = res1.json()["choices"][0]["message"]["content"]
            assert len(asst1) > 0

            # Turn 2: Follow-up question sharing the long prompt prefix
            payload2 = {
                "model": "smollm2",
                "messages": [
                    {"role": "user", "content": prompt_base + "What is a geodesic?"},
                    {"role": "assistant", "content": asst1},
                    {"role": "user", "content": "How do light rays bend around massive stars?"},
                ],
                "max_tokens": 16,
            }
            res2 = client.post("/v1/chat/completions", json=payload2)
            assert res2.status_code == 200
            assert "x-llmrt-prefix-hit-tokens" in res2.headers
            hit_tokens = int(res2.headers["x-llmrt-prefix-hit-tokens"])
            assert hit_tokens > 16, f"Expected real model prefix hit > 16, got {hit_tokens}"
            hit_ratio = float(res2.headers["x-llmrt-prefix-hit-ratio"])
            assert hit_ratio > 0.0, f"Expected positive hit ratio, got {hit_ratio}"
    finally:
        server.shutdown()
        server.server_close()
