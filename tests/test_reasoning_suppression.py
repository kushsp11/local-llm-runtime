"""Comprehensive tests for reasoning and thinking token suppression and filtering."""
from __future__ import annotations

import json
import threading
import time
from typing import Generator
import httpx
import pytest

from llmrt.server.app import ServerConfig, LLMRTEngine, create_server
from llmrt.server.reasoning import (
    ALL_CLOSE_TAGS,
    ALL_OPEN_TAGS,
    REASONING_TAG_PAIRS,
    ReasoningStreamFilter,
    extract_reasoning,
    strip_reasoning,
)


# =============================================================================
# Unit Tests: Marker Extraction & Stripping
# =============================================================================

def test_absent_reasoning_markers():
    """Verify clean text without reasoning tags is returned unchanged."""
    text = "Hello! I am a local assistant. How can I help you today?"
    clean, reasoning = extract_reasoning(text)
    assert clean == text
    assert reasoning is None
    assert strip_reasoning(text) == text


@pytest.mark.parametrize("open_tag,close_tag", REASONING_TAG_PAIRS)
def test_complete_reasoning_markers_all_formats(open_tag: str, close_tag: str):
    """Verify all recognized reasoning formats are stripped while preserving the answer."""
    raw = f"{open_tag}Here is a deep reasoning scratchpad.{close_tag}\n\nThe final answer is 42."
    clean, reasoning = extract_reasoning(raw)
    assert clean == "The final answer is 42."
    assert reasoning == "Here is a deep reasoning scratchpad."
    assert strip_reasoning(raw) == "The final answer is 42."


def test_case_insensitive_reasoning_markers():
    """Verify tags match case-insensitively (<Think>, <THINK>, etc.)."""
    raw = "<Think>Analyzing query...</Think>Hello!"
    clean, reasoning = extract_reasoning(raw)
    assert clean == "Hello!"
    assert reasoning == "Analyzing query..."

    raw_upper = "<THINK>Thinking...</THINK>Goodbye!"
    clean_u, reasoning_u = extract_reasoning(raw_upper)
    assert clean_u == "Goodbye!"
    assert reasoning_u == "Thinking..."


def test_unclosed_reasoning_marker_hit_token_limit():
    """Verify unclosed reasoning (token limit reached during thinking) yields empty answer."""
    raw = "<think>Step 1: Parse input\nStep 2: Calculate formula"
    clean, reasoning = extract_reasoning(raw)
    assert clean == ""
    assert reasoning == "Step 1: Parse input\nStep 2: Calculate formula"
    assert strip_reasoning(raw) == ""


def test_start_inside_thinking_prompt_prefixed():
    """Verify text starting inside thinking (with only closing tag) is stripped."""
    raw = "Thinking process already in flight...</think>\n\nResult: Complete"
    clean, reasoning = extract_reasoning(raw, prompt_has_open_think=True)
    assert clean == "Result: Complete"
    assert reasoning == "Thinking process already in flight..."


def test_multiple_reasoning_blocks():
    """Verify multiple reasoning blocks are all stripped."""
    raw = "<think>First thought</think>Part 1.<thought>Second thought</thought>Part 2."
    clean, reasoning = extract_reasoning(raw)
    assert "First thought" in (reasoning or "")
    assert "Second thought" in (reasoning or "")
    assert "Part 1.Part 2." in clean


# =============================================================================
# Unit Tests: Streaming Filter & Chunk Splitting
# =============================================================================

def test_stream_filter_absent_reasoning():
    """Verify standard text streams with zero interference or lag."""
    rf = ReasoningStreamFilter(include_reasoning=False)
    chunks = ["The ", "quick ", "brown ", "fox."]
    out = list(rf.filter_text_chunks(chunks))
    assert "".join(out) == "The quick brown fox."


def test_stream_filter_complete_single_chunk():
    """Verify single chunk containing full thinking tag emits only the answer."""
    rf = ReasoningStreamFilter(include_reasoning=False)
    chunks = ["<think>pondering</think>The answer is 42."]
    out = list(rf.filter_text_chunks(chunks))
    assert "".join(out) == "The answer is 42."


def test_stream_filter_chunk_split_opening_tag():
    """Verify split opening tag across chunks does not leak into output."""
    rf = ReasoningStreamFilter(include_reasoning=False)
    chunks = ["<", "th", "ink", ">", "Step 1: think", "</think>", "Hello world"]
    out = list(rf.filter_text_chunks(chunks))
    assert "".join(out) == "Hello world"
    # Ensure '<', 'th', 'ink' were never yielded
    assert not any("<" in c for c in out)


def test_stream_filter_chunk_split_closing_tag():
    """Verify split closing tag across chunks does not leak into output."""
    rf = ReasoningStreamFilter(include_reasoning=False)
    chunks = ["<think>Pondering...", "</", "th", "ink", ">", "Clean answer"]
    out = list(rf.filter_text_chunks(chunks))
    assert "".join(out) == "Clean answer"
    assert not any("Pondering" in c for c in out)
    assert not any("</" in c for c in out)


def test_stream_filter_fine_grained_fragmentation():
    """Stress test: 1-character token stream with split tags."""
    raw = "<think>deep reasoning</think>Hi!"
    chunks = [c for c in raw]
    rf = ReasoningStreamFilter(include_reasoning=False)
    out = list(rf.filter_text_chunks(chunks))
    assert "".join(out) == "Hi!"


def test_stream_filter_false_opening_tag():
    """Verify non-reasoning tags (e.g. <b> or <span) are yielded normally."""
    rf = ReasoningStreamFilter(include_reasoning=False)
    chunks = ["<", "span", " class='test'>", "Hello", "</span>"]
    out = list(rf.filter_text_chunks(chunks))
    assert "".join(out) == "<span class='test'>Hello</span>"


def test_stream_filter_opt_in_includes_reasoning():
    """Verify include_reasoning=True yields reasoning deltas then answer deltas."""
    rf = ReasoningStreamFilter(include_reasoning=True)
    chunks = ["<think>", "pondering", "</think>", "answer"]
    items = list(rf.filter_chunks(chunks))
    reasoning_text = "".join(i.reasoning for i in items if i.reasoning)
    answer_text = "".join(i.text for i in items if i.text)
    assert reasoning_text == "pondering"
    assert answer_text == "answer"


def test_stream_filter_unclosed_stream_exhausted():
    """Verify stream ending inside thought yields nothing when suppressed."""
    rf = ReasoningStreamFilter(include_reasoning=False)
    chunks = ["<think>", "still ", "thinking ", "never finished"]
    out = list(rf.filter_text_chunks(chunks))
    assert len(out) == 0
    assert rf.has_unclosed_thinking is True
    assert "never finished" in "".join(rf.extracted_thoughts)


# =============================================================================
# Server Integration Tests: End-to-End Endpoints
# =============================================================================

class MockReasoningModel:
    """Mock model that outputs reasoning tags before its response."""
    def __init__(self, raw_chunks: list[str]) -> None:
        self.raw_chunks = raw_chunks
        self.last_prompt = ""

    def generate_stream(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        self.last_prompt = prompt
        for chunk in self.raw_chunks:
            yield chunk


@pytest.fixture
def reasoning_server():
    """Start an ephemeral LLMRT test server with a reasoning model."""
    import socket
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()

    chunks = [
        "<think>\nHere's a thinking process:\n1. The user said hi.\n2. Reply politely.\n</think>\n\n",
        "Hello! ",
        "How can I ",
        "help you today?",
    ]
    mock_model = MockReasoningModel(chunks)
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="mock-reasoning-model",
    )
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        yield base_url, mock_model
    finally:
        server.shutdown()
        server.server_close()


def test_chat_completions_sync_suppresses_reasoning_by_default(reasoning_server):
    """Verify POST /v1/chat/completions (stream=False) returns clean answer without <think>."""
    base_url, _ = reasoning_server
    with httpx.Client(base_url=base_url) as client:
        res = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        })
        assert res.status_code == 200
        data = res.json()
        content = data["choices"][0]["message"]["content"]
        assert "<think>" not in content
        assert "thinking process" not in content
        assert content == "Hello! How can I help you today?"
        # By default, reasoning_content is omitted
        assert "reasoning_content" not in data["choices"][0]["message"]


def test_chat_completions_sync_opt_in_reasoning(reasoning_server):
    """Verify POST /v1/chat/completions with include_reasoning=True provides reasoning_content."""
    base_url, _ = reasoning_server
    with httpx.Client(base_url=base_url) as client:
        res = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "include_reasoning": True,
        })
        assert res.status_code == 200
        data = res.json()
        msg = data["choices"][0]["message"]
        assert msg["content"] == "Hello! How can I help you today?"
        assert "thinking process" in msg["reasoning_content"]


def test_chat_completions_stream_suppresses_reasoning_by_default(reasoning_server):
    """Verify POST /v1/chat/completions (stream=True) streams ONLY clean answer tokens."""
    base_url, _ = reasoning_server
    with httpx.Client(base_url=base_url) as client:
        with client.stream("POST", "/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }) as res:
            assert res.status_code == 200
            content_deltas = []
            reasoning_deltas = []
            for line in res.iter_lines():
                if line.startswith("data: "):
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    obj = json.loads(data_str)
                    choice = obj["choices"][0]
                    if "content" in choice["delta"]:
                        content_deltas.append(choice["delta"]["content"])
                    if "reasoning_content" in choice["delta"]:
                        reasoning_deltas.append(choice["delta"]["reasoning_content"])

            streamed_text = "".join(content_deltas)
            assert "<think>" not in streamed_text
            assert "thinking process" not in streamed_text
            assert streamed_text == "Hello! How can I help you today?"
            # Zero reasoning deltas emitted when not opted-in
            assert len(reasoning_deltas) == 0


def test_claude_messages_suppresses_reasoning_by_default(reasoning_server):
    """Verify POST /v1/messages returns clean text without <think>."""
    base_url, _ = reasoning_server
    with httpx.Client(base_url=base_url) as client:
        res = client.post("/v1/messages", json={
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        })
        assert res.status_code == 200
        data = res.json()
        text_block = data["content"][0]["text"]
        assert "<think>" not in text_block
        assert "thinking process" not in text_block
        assert text_block == "Hello! How can I help you today?"


def test_codex_responses_suppresses_reasoning_by_default(reasoning_server):
    """Verify POST /v1/responses returns clean text without <think>."""
    base_url, _ = reasoning_server
    with httpx.Client(base_url=base_url) as client:
        res = client.post("/v1/responses", json={
            "input": "hi",
            "stream": False,
        })
        assert res.status_code == 200
        data = res.json()
        text_part = data["output"][0]["content"][0]["text"]
        assert "<think>" not in text_part
        assert "thinking process" not in text_part
        assert text_part == "Hello! How can I help you today?"

