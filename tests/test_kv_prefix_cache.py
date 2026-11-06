"""Comprehensive Test Suite for KV Cache Prompt Prefix Reuse (Milestone 2).

Verifies:
1. KVCache.truncate (CPU, MLX, managed blocks, boundary conditions, invalid inputs).
2. MultiLayerIncrementalDecoder.truncate across layers and step counts.
3. PromptPrefixCache unit tests (active match, radix/branching match, LRU eviction, budget limits).
4. Bit-exact token equivalence between cold prefill and prefix reuse on real SmolLM2-135M.
5. Server multi-turn Claude Code (/v1/messages) and Codex (/v1/responses) telemetry headers.
"""
from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
import time
from typing import Generator

import httpx
import pytest

from llmrt.execution.causal_lm import CausalLM
from llmrt.execution.kv_cache import KVCache, KVCacheError
from llmrt.execution.kv_manager import KVBlock, KVResidencyManager, KVResidencyState
from llmrt.execution.multi_layer_decoder import MultiLayerIncrementalDecoder
from llmrt.execution.prefix_cache import PromptPrefixCache, common_prefix_length
from llmrt.server.app import LLMRTEngine, ServerConfig, create_server


SMOLLM_PATH = Path("models/SmolLM2-135M")


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ----------------------------------------------------------------------
# 1. Unit Tests: KVCache.truncate
# ----------------------------------------------------------------------

def test_kv_cache_truncate_cpu():
    """Verify KVCache.truncate on CPU list backend."""
    cache = KVCache(num_heads=2, head_dim=4, max_seq_len=64)

    # Append 8 tokens: shape [2, 8, 4]
    k_data = [[[float(t) for _ in range(4)] for t in range(8)] for _ in range(2)]
    v_data = [[[float(t * 10) for _ in range(4)] for t in range(8)] for _ in range(2)]

    cache.append(k_data, v_data)
    assert cache.seq_len == 8
    assert len(cache._k[0]) == 8

    # Truncate to 5
    cache.truncate(5)
    assert cache.seq_len == 5
    assert len(cache._k[0]) == 5
    assert len(cache._v[0]) == 5
    assert cache._k[0][4][0] == 4.0

    # No-op truncate
    cache.truncate(5)
    assert cache.seq_len == 5

    # Truncate to 0 resets
    cache.truncate(0)
    assert cache.seq_len == 0
    assert cache.is_empty()

    # Invalid boundary inputs
    with pytest.raises(KVCacheError):
        cache.truncate(-1)
    with pytest.raises(KVCacheError):
        cache.truncate(1)  # cache is empty (seq_len == 0)


def test_kv_cache_truncate_mlx():
    """Verify KVCache.truncate on unmanaged MLX arrays."""
    try:
        import mlx.core as mx
    except ImportError:
        pytest.skip("MLX core not available")

    cache = KVCache(num_heads=4, head_dim=32, max_seq_len=128)
    k = mx.ones((4, 24, 32))
    v = mx.ones((4, 24, 32)) * 2.0

    cache.append(k, v)
    assert cache.seq_len == 24

    # Truncate to 14
    cache.truncate(14)
    assert cache.seq_len == 14
    assert cache._k.shape == (4, 14, 32)
    assert cache._v.shape == (4, 14, 32)

    # Invalid boundary checks
    with pytest.raises(KVCacheError):
        cache.truncate(20)  # > 14
    with pytest.raises(KVCacheError):
        cache.truncate(-2)

    # Truncate to 0
    cache.truncate(0)
    assert cache.seq_len == 0
    assert cache._k is None


def test_kv_cache_truncate_managed_blocks():
    """Verify KVCache.truncate with KVResidencyManager managed blocks."""
    mgr = KVResidencyManager(kv_budget_bytes=1024 * 1024, block_size=16)
    cache = KVCache(num_heads=2, head_dim=8, residency_manager=mgr, block_size=16)

    try:
        import mlx.core as mx
        k = mx.ones((2, 40, 8))
        v = mx.ones((2, 40, 8))
        cache.append(k, v)
    except ImportError:
        k = [[[1.0] * 8 for _ in range(40)] for _ in range(2)]
        v = [[[1.0] * 8 for _ in range(40)] for _ in range(2)]
        cache.append(k, v)

    assert cache.seq_len == 40
    # 40 tokens in block_size 16 creates 3 blocks: [16, 16, 8]
    assert len(cache.blocks) == 3
    assert cache.blocks[0].token_count == 16
    assert cache.blocks[1].token_count == 16
    assert cache.blocks[2].token_count == 8

    # Truncate to 20: keep block 0 (16 tokens), slice block 1 to 4 tokens, drop block 2
    cache.truncate(20)
    assert cache.seq_len == 20
    assert len(cache.blocks) == 2
    assert cache.blocks[0].token_count == 16
    assert cache.blocks[1].token_count == 4
    assert cache.page_table.page_count == 2


# ----------------------------------------------------------------------
# 2. Unit Tests: MultiLayerIncrementalDecoder.truncate
# ----------------------------------------------------------------------

def test_multi_layer_decoder_truncate():
    """Verify truncate iterates all decoders and updates step_count."""
    class MockDecoder:
        def __init__(self):
            self.kv_cache = KVCache(num_heads=2, head_dim=4, max_seq_len=64)
            self.step_count = 0

    class MockMultiLayerDecoder:
        def __init__(self):
            self._decoders = [MockDecoder(), MockDecoder(), MockDecoder()]
            self.step_count = 0

        truncate = MultiLayerIncrementalDecoder.truncate

    mld = MockMultiLayerDecoder()
    for d in mld._decoders:
        k = [[[1.0] * 4 for _ in range(12)] for _ in range(2)]
        v = [[[2.0] * 4 for _ in range(12)] for _ in range(2)]
        d.kv_cache.append(k, v)
        d.step_count = 12
    mld.step_count = 12

    mld.truncate(7)
    assert mld.step_count == 7
    for d in mld._decoders:
        assert d.step_count == 7
        assert d.kv_cache.seq_len == 7


# ----------------------------------------------------------------------
# 3. Unit Tests: PromptPrefixCache
# ----------------------------------------------------------------------

def test_prompt_prefix_cache_matching_and_lru():
    """Verify exact, prefix, branching, and LRU behavior of PromptPrefixCache."""
    cache = PromptPrefixCache(max_tokens=60, min_reuse_tokens=4)

    # 1. Empty cache
    assert cache.match_prefix([1, 2, 3, 4, 5]) == 0

    # 2. Add sequence: 10 tokens
    seq1_prompt = [10, 20, 30, 40, 50]
    seq1_gen = [60, 70, 80, 90, 100]
    cache.update(seq1_prompt, seq1_gen)
    assert cache.active_prefix_tokens == tuple(seq1_prompt + seq1_gen)

    # Exact prefix query
    assert cache.match_prefix([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110]) == 10
    # Shorter matching prefix
    assert cache.match_prefix([10, 20, 30, 40, 999, 888]) == 4
    # Below min_reuse_tokens
    p_short = cache.match_prefix([10, 20, 30, 999])
    assert p_short == 3
    assert p_short < cache.min_reuse_tokens

    # 3. Branching: add second sequence sharing 4 leading tokens
    seq2 = [10, 20, 30, 40, 200, 201, 202, 203]
    cache.update(seq2)
    assert cache.active_prefix_tokens == tuple(seq2)

    # Can match both branches
    assert cache.match_prefix([10, 20, 30, 40, 200, 201, 202, 203, 999]) == 8
    assert cache.match_prefix([10, 20, 30, 40, 50, 60, 70, 80, 999]) == 8

    # 4. LRU Eviction under max_tokens=60
    # Currently cached: seq1 (10) + seq2 (8) = 18 tokens
    for i in range(5):
        cache.update([1000 + i] * 12)

    # Verify total cached tokens <= 60
    stats = cache.get_stats()
    assert stats["total_cached_tokens"] <= 60
    assert stats["cached_entries"] > 0

    # 5. Clear
    cache.clear()
    assert cache.active_prefix_tokens == ()
    assert cache.get_stats()["total_cached_tokens"] == 0
    assert cache.match_prefix(seq2) == 0


# ----------------------------------------------------------------------
# 4. Bit-Exact Equivalence: Cold Prefill vs. Prefix Reuse on SmolLM2
# ----------------------------------------------------------------------

def test_bit_exact_prefix_reuse_smollm():
    """Verify bit-exact output equivalence between cold prefill and prefix reuse."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))

    # Turn 1: 18 tokens prompt
    prompt_turn1 = "The solar system consists of the Sun and the planets orbiting around it including"
    out_turn1 = lm.generate(prompt_turn1, max_new_tokens=6, use_prefix_cache=True, add_bos=True)
    assert len(out_turn1) == 6
    gen_text_turn1 = lm.tokenizer.decode(out_turn1)

    # Turn 2 prompt: Extends Turn 1 prompt + generated output with new suffix
    prompt_turn2 = prompt_turn1 + gen_text_turn1 + " Mercury, Venus, Earth, Mars, and"

    # Method A: Prefix Reuse (active cache has Turn 1)
    out_turn2_reused = lm.generate(prompt_turn2, max_new_tokens=6, use_prefix_cache=True, add_bos=True)
    hit_tokens = lm.last_prefix_hit_tokens
    assert hit_tokens >= lm.prefix_cache.min_reuse_tokens, f"Expected prefix hit, got {hit_tokens}"
    assert lm.last_prefix_hit_ratio > 0.0

    # Method B: Full Cold Prefill from scratch
    lm.clear_prefix_cache()
    lm.reset()
    out_turn2_cold = lm.generate(prompt_turn2, max_new_tokens=6, use_prefix_cache=False, add_bos=True)
    assert lm.last_prefix_hit_tokens == 0

    # Bit-exact assertion
    assert out_turn2_reused == out_turn2_cold, (
        f"Bit-exact equivalence failed!\nReused: {out_turn2_reused}\nCold:   {out_turn2_cold}"
    )


# ----------------------------------------------------------------------
# 5. Server Multi-Turn Tests: Claude Code (/v1/messages) & Codex (/v1/responses)
# ----------------------------------------------------------------------

class MockPrefixModel:
    """Deterministic mock model that implements prefix caching for server integration tests."""

    def __init__(self) -> None:
        self.model_name = "mock-prefix-model"
        self.prefix_cache = PromptPrefixCache(max_tokens=4096, min_reuse_tokens=4)
        self.last_prefix_hit_tokens: int = 0
        self.last_prefix_prefilled_tokens: int = 0
        self.last_prefix_hit_ratio: float = 0.0
        self.tokenizer = self

    # Dummy tokenizer for mock
    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        # Simple whitespace/char tokenization for deterministic testing
        tokens = [ord(c) for c in text[:128]]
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
        prompt_ids = self.encode(prompt) if isinstance(prompt, str) else list(prompt)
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

        gen_tokens = [100, 101, 102]
        self.prefix_cache.update(prompt_ids, gen_tokens)

        for tok in gen_tokens:
            yield f"tok_{tok} "


@pytest.fixture
def prefix_server():
    """Spin up local test server with mock prefix caching model."""
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path="mock-prefix-model",
        device_capacity_bytes=1024 * 1024 * 1024,
    )
    mock_model = MockPrefixModel()
    engine = LLMRTEngine(cfg, model=mock_model)
    engine.model_name = "mock-prefix-model"

    server = create_server(cfg, engine=engine)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    yield base_url
    server.shutdown()
    server.server_close()


def test_server_claude_code_multi_turn_prefix_headers(prefix_server: str):
    """Verify multi-turn Claude Code conversation (/v1/messages) reports prefix hit on Turn 2+."""
    client = httpx.Client(base_url=prefix_server, timeout=10.0)

    # Turn 1
    messages = [{"role": "user", "content": "Hello Claude, please write a factorial function in python."}]
    res1 = client.post(
        "/v1/messages",
        headers={"x-api-key": "test-key", "anthropic-version": "2023-06-01"},
        json={"model": "mock-prefix-model", "messages": messages, "max_tokens": 32},
    )
    assert res1.status_code == 200
    assert "x-llmrt-prefix-hit-tokens" in res1.headers
    # First turn: cold prefill
    assert int(res1.headers["x-llmrt-prefix-hit-tokens"]) == 0
    assert int(res1.headers["x-llmrt-prefix-prefilled-tokens"]) > 0

    assistant_msg = res1.json()["content"][0]["text"]

    # Turn 2: Append assistant reply + new user prompt
    messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": "Great, now write unit tests for it."})

    res2 = client.post(
        "/v1/messages",
        headers={"x-api-key": "test-key", "anthropic-version": "2023-06-01"},
        json={"model": "mock-prefix-model", "messages": messages, "max_tokens": 32},
    )
    assert res2.status_code == 200
    assert "x-llmrt-prefix-hit-tokens" in res2.headers
    # Turn 2: prefix hit!
    hit_tokens = int(res2.headers["x-llmrt-prefix-hit-tokens"])
    assert hit_tokens > 0, f"Expected prefix hit > 0 on Turn 2, got {hit_tokens}"
    assert float(res2.headers["x-llmrt-prefix-hit-ratio"]) > 0.0


def test_server_codex_multi_turn_prefix_headers(prefix_server: str):
    """Verify multi-turn Codex loop (/v1/responses) reports prefix hit on Turn 2+."""
    client = httpx.Client(base_url=prefix_server, timeout=10.0)

    # Turn 1
    payload1 = {
        "model": "mock-prefix-model",
        "input": "Refactor the authentication module to use bearer tokens.",
        "max_output_tokens": 32,
    }
    res1 = client.post("/v1/responses", headers={"Authorization": "Bearer test-key"}, json=payload1)
    assert res1.status_code == 200
    assert "x-llmrt-prefix-hit-tokens" in res1.headers
    assert int(res1.headers["x-llmrt-prefix-hit-tokens"]) == 0

    # Turn 2
    payload2 = {
        "model": "mock-prefix-model",
        "input": "Refactor the authentication module to use bearer tokens. And make sure tokens expire in 1 hour.",
        "max_output_tokens": 32,
    }
    res2 = client.post("/v1/responses", headers={"Authorization": "Bearer test-key"}, json=payload2)
    assert res2.status_code == 200
    assert "x-llmrt-prefix-hit-tokens" in res2.headers
    hit_tokens = int(res2.headers["x-llmrt-prefix-hit-tokens"])
    assert hit_tokens > 0, f"Expected prefix hit > 0 on Turn 2, got {hit_tokens}"
    assert float(res2.headers["x-llmrt-prefix-hit-ratio"]) > 0.0


def test_server_openai_chat_prefix_headers(prefix_server: str):
    """Verify /v1/chat/completions reports prefix reuse telemetry."""
    client = httpx.Client(base_url=prefix_server, timeout=10.0)

    prompt_base = "You are a helpful coding assistant. " * 3
    msgs1 = [{"role": "user", "content": prompt_base + "Tell me a joke."}]
    res1 = client.post("/v1/chat/completions", json={"model": "mock-prefix-model", "messages": msgs1})
    assert res1.status_code == 200
    assert int(res1.headers["x-llmrt-prefix-hit-tokens"]) == 0

    msgs2 = [{"role": "user", "content": prompt_base + "Tell me another joke."}]
    res2 = client.post("/v1/chat/completions", json={"model": "mock-prefix-model", "messages": msgs2})
    assert res2.status_code == 200
    assert int(res2.headers["x-llmrt-prefix-hit-tokens"]) > 0
    assert float(res2.headers["x-llmrt-prefix-hit-ratio"]) > 0.0


def test_server_streaming_prefix_headers(prefix_server: str):
    """Verify streaming endpoints deliver prefix telemetry headers."""
    client = httpx.Client(base_url=prefix_server, timeout=10.0)

    prompt_base = "Prefix streaming test prompt with repeated content. " * 3
    msgs1 = [{"role": "user", "content": prompt_base + "Turn 1"}]
    with client.stream("POST", "/v1/chat/completions", json={"model": "mock-prefix-model", "messages": msgs1, "stream": True}) as res1:
        assert res1.status_code == 200
        assert "x-llmrt-prefix-hit-tokens" in res1.headers
        assert int(res1.headers["x-llmrt-prefix-hit-tokens"]) == 0
        list(res1.iter_lines())

    msgs2 = [{"role": "user", "content": prompt_base + "Turn 2"}]
    with client.stream("POST", "/v1/chat/completions", json={"model": "mock-prefix-model", "messages": msgs2, "stream": True}) as res2:
        assert res2.status_code == 200
        assert "x-llmrt-prefix-hit-tokens" in res2.headers
        assert int(res2.headers["x-llmrt-prefix-hit-tokens"]) > 0


def test_causal_lm_generate_stream_prefix_reuse():
    """Verify CausalLM.generate_stream reuses prompt prefixes on real SmolLM2."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))

    prompt1 = "Artificial intelligence research has developed deep neural networks that"
    chunks1 = list(lm.generate_stream(prompt1, max_new_tokens=8, use_prefix_cache=True))
    assert len(chunks1) > 0
    gen_text = "".join(chunks1)

    prompt2 = prompt1 + gen_text + " and these models can achieve remarkable"
    chunks2 = list(lm.generate_stream(prompt2, max_new_tokens=8, use_prefix_cache=True))
    assert len(chunks2) > 0
    assert lm.last_prefix_hit_tokens >= lm.prefix_cache.min_reuse_tokens
    assert lm.last_prefix_hit_ratio > 0.0


def test_causal_lm_speculative_stream_prefix_reuse():
    """Verify CausalLM.generate_speculative_stream reuses prompt prefixes on real SmolLM2."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))

    prompt1 = "The solar system contains multiple rocky and gas giant planets such as"
    chunks1 = list(lm.generate_speculative_stream(prompt1, max_new_tokens=8, use_prefix_cache=True))
    assert len(chunks1) > 0
    gen_text = "".join(chunks1)

    prompt2 = prompt1 + gen_text + " Jupiter and Saturn which have"
    chunks2 = list(lm.generate_speculative_stream(prompt2, max_new_tokens=8, use_prefix_cache=True))
    assert len(chunks2) > 0
    assert lm.last_prefix_hit_tokens >= lm.prefix_cache.min_reuse_tokens
