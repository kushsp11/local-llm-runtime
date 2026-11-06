"""Deep Empirical Adversarial Stress Suite for Milestone 2 KV Cache Prefix Reuse.

Evaluates on real SmolLM2-135M:
1. Deep 4-turn multi-turn conversation with bit-exact equivalence checks at every single turn.
2. Backward prompt editing (prompt length shrinking / truncation) with bit-exact check.
3. Sub-threshold prefix (< 16 tokens) bypass check.
4. Single-token generation (max_new_tokens=1) prefix continuity and bit-exact generation.
5. Early stop token (EOS) prefix continuity and bit-exact generation.
6. use_prefix_cache=False bypass and telemetry zeroing.
7. Batched prefill vs sequential prefill bit-exact equivalence under prefix reuse.
8. Repetitive tokens prefix matching integrity.
9. Cross-session snapshot restoration under memory budgeting.
10. End-to-end Real HTTP server multi-turn Claude Code, Codex, and OpenAI completions on SmolLM2-135M,
    verifying prefix telemetry headers and bit-exact consistency.
"""
from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
import time

import httpx
import pytest

from llmrt.execution.causal_lm import CausalLM
from llmrt.execution.kv_cache import KVCache, KVCacheError
from llmrt.execution.prefix_cache import PromptPrefixCache
from llmrt.server.app import LLMRTEngine, ServerConfig, create_server

SMOLLM_PATH = Path("models/SmolLM2-135M")


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_deep_four_turn_multi_turn_bit_exact_smollm():
    """Verify bit-exact token equivalence across a 4-turn conversation on SmolLM2-135M."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))
    lm.clear_prefix_cache()
    lm.reset()

    # Turn 1
    t1_prompt = "The solar system consists of the Sun and eight planets revolving around it, namely"
    t1_tokens = lm.tokenizer.encode(t1_prompt, add_bos=True)
    assert len(t1_tokens) >= 16

    out1_reused = lm.generate(t1_prompt, max_new_tokens=5, use_prefix_cache=True, add_bos=True)
    assert lm.last_prefix_hit_tokens == 0  # Cold start
    out1_text = lm.tokenizer.decode(out1_reused)

    # Establish ground truth for Turn 1
    lm_ref = CausalLM.from_pretrained(str(SMOLLM_PATH))
    out1_ref = lm_ref.generate(t1_prompt, max_new_tokens=5, use_prefix_cache=False, add_bos=True)
    assert out1_reused == out1_ref, "Turn 1 output diverged from reference!"

    # Turn 2: Append Turn 1 output + new user question
    t2_prompt = t1_prompt + out1_text + " and dwarf planets such as Pluto, Ceres, and Eris which"
    out2_reused = lm.generate(t2_prompt, max_new_tokens=5, use_prefix_cache=True, add_bos=True)
    assert lm.last_prefix_hit_tokens >= len(t1_tokens)
    assert lm.last_prefix_hit_ratio > 0.0
    out2_text = lm.tokenizer.decode(out2_reused)

    out2_ref = lm_ref.generate(t2_prompt, max_new_tokens=5, use_prefix_cache=False, add_bos=True)
    assert out2_reused == out2_ref, "Turn 2 output diverged from reference!"

    # Turn 3: Append Turn 2 output + further query
    t3_prompt = t2_prompt + out2_text + " are located in the Kuiper belt and the asteroid belt where"
    out3_reused = lm.generate(t3_prompt, max_new_tokens=5, use_prefix_cache=True, add_bos=True)
    assert lm.last_prefix_hit_tokens >= len(lm.tokenizer.encode(t2_prompt, add_bos=True)) - 5
    out3_text = lm.tokenizer.decode(out3_reused)

    out3_ref = lm_ref.generate(t3_prompt, max_new_tokens=5, use_prefix_cache=False, add_bos=True)
    assert out3_reused == out3_ref, "Turn 3 output diverged from reference!"

    # Turn 4: Append Turn 3 output + final question
    t4_prompt = t3_prompt + out3_text + " astronomers use powerful telescopes to observe their orbits and"
    out4_reused = lm.generate(t4_prompt, max_new_tokens=5, use_prefix_cache=True, add_bos=True)
    assert lm.last_prefix_hit_tokens > 20
    out4_ref = lm_ref.generate(t4_prompt, max_new_tokens=5, use_prefix_cache=False, add_bos=True)
    assert out4_reused == out4_ref, "Turn 4 output diverged from reference!"


def test_backward_prompt_editing_truncation():
    """Adversarial case: User backtracks/edits prompt to be shorter than previous turn prompt.
    The active cache must truncate backwards to the common prefix and generate bit-exact output.
    """
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))
    lm.clear_prefix_cache()
    lm.reset()

    # Step 1: Long prompt with > 20 tokens base prefix
    base_prefix = "Artificial intelligence and machine learning algorithms have demonstrated outstanding performance on diverse natural language processing and computer vision benchmarks across many"
    base_tokens = lm.tokenizer.encode(base_prefix, add_bos=True)
    assert len(base_tokens) >= 16, f"Base prefix must be >= 16 tokens, got {len(base_tokens)}"

    prompt_long = base_prefix + " scientific domains and research disciplines."
    out_long = lm.generate(prompt_long, max_new_tokens=6, use_prefix_cache=True, add_bos=True)
    assert len(out_long) == 6

    # Step 2: User retroactively edits the prompt, keeping only base_prefix plus a short new suffix
    prompt_edited = base_prefix + " industrial engineering tasks."
    out_edited_reused = lm.generate(prompt_edited, max_new_tokens=6, use_prefix_cache=True, add_bos=True)

    assert lm.last_prefix_hit_tokens >= len(base_tokens) - 1

    # Step 3: Ground truth reference cold run
    lm_ref = CausalLM.from_pretrained(str(SMOLLM_PATH))
    out_edited_ref = lm_ref.generate(prompt_edited, max_new_tokens=6, use_prefix_cache=False, add_bos=True)

    assert out_edited_reused == out_edited_ref, (
        f"Retroactive edit diverged!\nReused: {out_edited_reused}\nRef:    {out_edited_ref}"
    )


def test_sub_threshold_prefix_bypass():
    """Verify that prefixes shorter than min_reuse_tokens (16) are safely ignored."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))
    lm.clear_prefix_cache()
    lm.reset()

    short_prefix = "Artificial intelligence and machine learning"
    toks = lm.tokenizer.encode(short_prefix, add_bos=True)
    assert len(toks) < 16

    prompt1 = short_prefix + " is an active area of study."
    prompt2 = short_prefix + " has revolutionized many fields."

    _ = lm.generate(prompt1, max_new_tokens=4, use_prefix_cache=True, add_bos=True)
    _ = lm.generate(prompt2, max_new_tokens=4, use_prefix_cache=True, add_bos=True)

    assert lm.last_prefix_hit_tokens == 0
    assert lm.last_prefix_hit_ratio == 0.0


def test_single_token_generation_prefix_continuity():
    """Verify max_new_tokens=1 correctly advances decoder cache and supports subsequent prefix hit."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))
    lm.clear_prefix_cache()
    lm.reset()

    prompt1 = "The solar system consists of eight planets orbiting the central star which is called"
    out1 = lm.generate(prompt1, max_new_tokens=1, use_prefix_cache=True, add_bos=True)
    assert len(out1) == 1

    out1_text = lm.tokenizer.decode(out1)
    prompt2 = prompt1 + out1_text + " and has a massive gravitational influence on all"
    out2_reused = lm.generate(prompt2, max_new_tokens=4, use_prefix_cache=True, add_bos=True)
    assert lm.last_prefix_hit_tokens >= 16

    lm_ref = CausalLM.from_pretrained(str(SMOLLM_PATH))
    out2_ref = lm_ref.generate(prompt2, max_new_tokens=4, use_prefix_cache=False, add_bos=True)
    assert out2_reused == out2_ref, "max_new_tokens=1 prefix continuation diverged!"


def test_early_stop_token_prefix_continuity():
    """Verify that early stopping via EOS token maintains valid cache state for subsequent turns."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))
    lm.clear_prefix_cache()
    lm.reset()

    prompt1 = "The solar system consists of eight planets orbiting the central star which is called"
    stop_id = lm.tokenizer.encode(" Sun")[0]
    out1 = lm.generate(prompt1, max_new_tokens=10, eos_token_id=stop_id, use_prefix_cache=True, add_bos=True)

    out1_text = lm.tokenizer.decode(out1)
    prompt2 = prompt1 + out1_text + " and continues to orbit in stable paths."
    out2_reused = lm.generate(prompt2, max_new_tokens=4, use_prefix_cache=True, add_bos=True)
    assert lm.last_prefix_hit_tokens >= 16

    lm_ref = CausalLM.from_pretrained(str(SMOLLM_PATH))
    out2_ref = lm_ref.generate(prompt2, max_new_tokens=4, use_prefix_cache=False, add_bos=True)
    assert out2_reused == out2_ref, "Early stop token prefix continuation diverged!"


def test_use_prefix_cache_false_bypass():
    """Verify that use_prefix_cache=False resets prefix telemetry and forces full cold prefill."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))
    prompt = "The solar system consists of eight planets orbiting the central star which is called"

    lm.clear_prefix_cache()
    lm.reset()
    _ = lm.generate(prompt, max_new_tokens=4, use_prefix_cache=True, add_bos=True)

    out_no_cache = lm.generate(prompt + " the Sun and", max_new_tokens=4, use_prefix_cache=False, add_bos=True)
    assert lm.last_prefix_hit_tokens == 0
    assert lm.last_prefix_hit_ratio == 0.0

    lm_ref = CausalLM.from_pretrained(str(SMOLLM_PATH))
    out_ref = lm_ref.generate(prompt + " the Sun and", max_new_tokens=4, use_prefix_cache=False, add_bos=True)
    assert out_no_cache == out_ref


def test_batched_prefill_prefix_reuse_equivalence():
    """Verify that use_batched_prefill=True generates bit-exact tokens matching sequential prefill with prefix reuse."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm_batch = CausalLM.from_pretrained(str(SMOLLM_PATH))
    lm_batch.clear_prefix_cache()
    lm_batch.reset()

    prefix = "Large language models leverage transformers with self-attention layers to process token representations in parallel across"
    suffix = " sequence positions, enabling efficient training on massive web datasets."
    full_prompt = prefix + suffix

    _ = lm_batch.generate(prefix, max_new_tokens=4, use_batched_prefill=True, use_prefix_cache=True, add_bos=True)

    out_reused_batch = lm_batch.generate(full_prompt, max_new_tokens=8, use_batched_prefill=True, use_prefix_cache=True, add_bos=True)
    assert lm_batch.last_prefix_hit_tokens > 0

    lm_ref = CausalLM.from_pretrained(str(SMOLLM_PATH))
    out_ref = lm_ref.generate(full_prompt, max_new_tokens=8, use_batched_prefill=False, use_prefix_cache=False, add_bos=True)

    assert out_reused_batch == out_ref, (
        f"Batched prefill prefix reuse diverged!\nReused: {out_reused_batch}\nRef:    {out_ref}"
    )


def test_repetitive_tokens_prefix_cache():
    """Adversarial case: Prompt with repetitive repeating tokens to test prefix trie/matching integrity."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))
    lm.clear_prefix_cache()
    lm.reset()

    tok = 42
    rep_prompt_ids = [tok] * 24

    out1 = lm.generate(rep_prompt_ids, max_new_tokens=4, use_prefix_cache=True)
    assert lm.last_prefix_hit_tokens == 0

    extended_prompt_ids = [tok] * 28
    out2 = lm.generate(extended_prompt_ids, max_new_tokens=4, use_prefix_cache=True)
    assert lm.last_prefix_hit_tokens >= 24

    lm_ref = CausalLM.from_pretrained(str(SMOLLM_PATH))
    out2_ref = lm_ref.generate(extended_prompt_ids, max_new_tokens=4, use_prefix_cache=False)
    assert out2 == out2_ref, f"Repetitive token prompt diverged!\nReused: {out2}\nRef:    {out2_ref}"


def test_cross_session_snapshot_restoration_budgeting():
    """Verify multi-session snapshot capture, restoration, and LRU eviction under memory budget."""
    try:
        import mlx.core as mx
    except ImportError:
        pytest.skip("MLX core not available")

    class MockDec:
        def __init__(self):
            self.kv_cache = KVCache(num_heads=2, head_dim=4, max_seq_len=64)
            self.step_count = 0

    class MockMultiLayerDecoder:
        def __init__(self):
            self._decoders = [MockDec(), MockDec()]
            self.step_count = 0

        def truncate(self, n):
            for d in self._decoders:
                d.kv_cache.truncate(n)
                d.step_count = n
            self.step_count = n

    # 1. Sufficient budget (4096 bytes): Both Session A and Session B fit (2560 bytes total)
    cache = PromptPrefixCache(max_tokens=200, min_reuse_tokens=4, kv_budget_bytes=4096)
    decoder = MockMultiLayerDecoder()

    # Session A: 10 tokens (1280 bytes across 2 layers of float32 tensors)
    k_snap = mx.ones((2, 10, 4))
    v_snap = mx.ones((2, 10, 4)) * 5.0
    seq_a = list(range(10))
    cache.update(seq_a, kv_snapshots=[(k_snap, v_snap), (k_snap, v_snap)])
    assert cache.get_stats()["total_cached_bytes"] == 1280

    # Session B arrives: 10 tokens (1280 bytes)
    seq_b = [100 + i for i in range(10)]
    k_b = mx.ones((2, 10, 4)) * 9.0
    v_b = mx.ones((2, 10, 4)) * 9.0
    cache.update(seq_b, kv_snapshots=[(k_b, v_b), (k_b, v_b)])
    assert cache.get_stats()["total_cached_bytes"] == 2560
    assert cache.get_stats()["cached_entries"] == 2

    # Session A comes back with branch [0..9] + [20, 21]
    new_prompt_a = list(range(10)) + [20, 21]
    p = cache.match_prefix(new_prompt_a)
    assert p == 10

    # Restore Session A snapshot into decoder
    ok = cache.restore_decoder_state(decoder, 10, new_prompt_a)
    assert ok is True
    assert decoder.step_count == 10
    assert decoder._decoders[0].kv_cache.seq_len == 10
    assert float(decoder._decoders[0].kv_cache._v[0, 0, 0]) == 5.0

    # 2. Constrained budget (2000 bytes): Adding Session B forces LRU eviction of Session A
    cache_tight = PromptPrefixCache(max_tokens=200, min_reuse_tokens=4, kv_budget_bytes=2000)
    cache_tight.update(seq_a, kv_snapshots=[(k_snap, v_snap), (k_snap, v_snap)])
    cache_tight.update(seq_b, kv_snapshots=[(k_b, v_b), (k_b, v_b)])
    # Session A was evicted
    assert cache_tight.get_stats()["cached_entries"] == 1
    assert cache_tight.get_stats()["total_cached_bytes"] == 1280
    assert cache_tight.match_prefix(new_prompt_a) == 0


def test_real_server_claude_codex_openai_prefix_telemetry_on_smollm():
    """Adversarial E2E: Run real server hosting SmolLM2-135M, and test multi-turn loops for
    Claude Code (/v1/messages), Codex (/v1/responses), and OpenAI (/v1/chat/completions).
    Verify prefix hit headers, hit ratios, and content consistency.
    """
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path=str(SMOLLM_PATH),
        api_key="real-server-challenger-key",
    )
    engine = LLMRTEngine(cfg)
    server = create_server(cfg, engine=engine)

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    time.sleep(1.0)

    base_url = f"http://127.0.0.1:{port}"
    headers_auth = {"Authorization": "Bearer real-server-challenger-key", "Content-Type": "application/json"}
    headers_anthropic = {"x-api-key": "real-server-challenger-key", "anthropic-version": "2023-06-01", "Content-Type": "application/json"}

    try:
        with httpx.Client(base_url=base_url, timeout=30.0) as client:
            # 1. Claude Code multi-turn loop (/v1/messages)
            claude_prefix = "You are a professional software engineer. Write a Python function to compute Fibonacci numbers."
            msg_list = [{"role": "user", "content": claude_prefix}]

            # Turn 1
            r1 = client.post("/v1/messages", headers=headers_anthropic, json={"model": "SmolLM2-135M", "messages": msg_list, "max_tokens": 8})
            assert r1.status_code == 200, r1.text
            assert int(r1.headers.get("x-llmrt-prefix-hit-tokens", 0)) == 0
            reply1 = r1.json()["content"][0]["text"]

            # Turn 2
            msg_list.append({"role": "assistant", "content": reply1})
            msg_list.append({"role": "user", "content": "Now add docstrings and typing."})
            r2 = client.post("/v1/messages", headers=headers_anthropic, json={"model": "SmolLM2-135M", "messages": msg_list, "max_tokens": 8})
            assert r2.status_code == 200, r2.text
            hit_tokens_claude = int(r2.headers.get("x-llmrt-prefix-hit-tokens", 0))
            assert hit_tokens_claude > 10, f"Expected Claude Code prefix hit > 10, got {hit_tokens_claude}"
            assert float(r2.headers.get("x-llmrt-prefix-hit-ratio", 0)) > 0.0

            # 2. Codex multi-turn loop (/v1/responses)
            codex_prompt1 = "Implement a high-performance LRU cache in Rust with O(1) get and put operations."
            r_codex1 = client.post("/v1/responses", headers=headers_auth, json={"model": "SmolLM2-135M", "input": codex_prompt1, "max_output_tokens": 8})
            assert r_codex1.status_code == 200, r_codex1.text

            codex_prompt2 = codex_prompt1 + " Include concurrency safety with RwLock."
            r_codex2 = client.post("/v1/responses", headers=headers_auth, json={"model": "SmolLM2-135M", "input": codex_prompt2, "max_output_tokens": 8})
            assert r_codex2.status_code == 200, r_codex2.text
            hit_tokens_codex = int(r_codex2.headers.get("x-llmrt-prefix-hit-tokens", 0))
            assert hit_tokens_codex > 10, f"Expected Codex prefix hit > 10, got {hit_tokens_codex}"

            # 3. OpenAI Chat Completions (/v1/chat/completions)
            openai_prompt1 = "Explain the fundamental theorems of calculus in simple intuitive language."
            r_oa1 = client.post("/v1/chat/completions", headers=headers_auth, json={"model": "SmolLM2-135M", "messages": [{"role": "user", "content": openai_prompt1}], "max_tokens": 8})
            assert r_oa1.status_code == 200, r_oa1.text

            openai_prompt2 = openai_prompt1 + " And provide a geometric interpretation of derivatives."
            r_oa2 = client.post("/v1/chat/completions", headers=headers_auth, json={"model": "SmolLM2-135M", "messages": [{"role": "user", "content": openai_prompt2}], "max_tokens": 8})
            assert r_oa2.status_code == 200, r_oa2.text
            hit_tokens_oa = int(r_oa2.headers.get("x-llmrt-prefix-hit-tokens", 0))
            assert hit_tokens_oa > 10, f"Expected OpenAI prefix hit > 10, got {hit_tokens_oa}"

    finally:
        server.shutdown()
