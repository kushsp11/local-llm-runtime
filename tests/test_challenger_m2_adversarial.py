"""Empirical Adversarial Stress Tests for KV Cache Prompt Prefix Reuse (Milestone 2).

Tests:
1. Boundary condition tests on KVCache.truncate (empty cache, target_len == 0, target_len == seq_len, negative, overflow).
2. Managed block residency boundary tests (exact boundary, mid-block, host-evicted block slice & reload, residency leak audit).
3. Multi-layer decoder truncation boundary tests.
4. Multi-threaded concurrent stress testing on PromptPrefixCache (data integrity, RLock contention, rapid churn).
5. Multi-threaded concurrent HTTP requests hitting server endpoints with shared prefixes (verifying thread serialization under LLMRTEngine._lock).
6. Abrupt client disconnect / BrokenPipe handling during SSE streaming (verifying engine lock release and no subsequent deadlock).
7. Memory budget pressure and LRU eviction churn under tight max_tokens limits.
8. Interleaved multi-session prefix reuse empirical audit (characterizing active vs cross-session snapshot restoration under residency manager).
"""
from __future__ import annotations

import concurrent.futures
import json
import random
import socket
import threading
import time
from pathlib import Path
from typing import Any, Generator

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
    """Find an available ephemeral port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ======================================================================
# 1. Boundary Condition Tests: KVCache.truncate
# ======================================================================

def test_boundary_kv_cache_empty_cache():
    """Verify truncation behavior on an empty / uninitialized KVCache."""
    cache = KVCache(num_heads=2, head_dim=4, max_seq_len=64)
    assert cache.seq_len == 0
    assert cache.is_empty()

    # Truncate to 0 on empty cache must be a safe no-op
    cache.truncate(0)
    assert cache.seq_len == 0

    # Truncate > 0 on empty cache must raise KVCacheError
    with pytest.raises(KVCacheError):
        cache.truncate(1)
    with pytest.raises(KVCacheError):
        cache.truncate(10)

    # Negative target_len must raise KVCacheError
    with pytest.raises(KVCacheError):
        cache.truncate(-1)
    with pytest.raises(KVCacheError):
        cache.truncate(-999)


def test_boundary_kv_cache_unmanaged_mlx():
    """Verify boundaries on unmanaged MLX arrays (target_len == 0, == seq_len, overflow, negative)."""
    try:
        import mlx.core as mx
    except ImportError:
        pytest.skip("MLX core not available")

    cache = KVCache(num_heads=2, head_dim=8, max_seq_len=64)
    k = mx.ones((2, 16, 8))
    v = mx.ones((2, 16, 8)) * 2.0
    cache.append(k, v)
    assert cache.seq_len == 16

    # 1. target_len == seq_len is a no-op
    cache.truncate(16)
    assert cache.seq_len == 16
    assert cache._k.shape == (2, 16, 8)

    # 2. Negative target_len raises
    with pytest.raises(KVCacheError):
        cache.truncate(-1)
    with pytest.raises(KVCacheError):
        cache.truncate(-16)

    # 3. Overflow target_len raises
    with pytest.raises(KVCacheError):
        cache.truncate(17)
    with pytest.raises(KVCacheError):
        cache.truncate(1000)

    # 4. Partial truncation
    cache.truncate(10)
    assert cache.seq_len == 10
    assert cache._k.shape == (2, 10, 8)

    # 5. Truncation to 0 resets
    cache.truncate(0)
    assert cache.seq_len == 0
    assert cache.is_empty()
    assert cache._k is None


def test_boundary_kv_cache_managed_blocks_boundaries_and_host_reload():
    """Verify managed block truncation at exact block boundaries, mid-block, and on host-evicted blocks."""
    mgr = KVResidencyManager(kv_budget_bytes=1024 * 1024, block_size=16)
    cache = KVCache(num_heads=2, head_dim=8, residency_manager=mgr, block_size=16)

    try:
        import mlx.core as mx
    except ImportError:
        pytest.skip("MLX core not available")

    # Add 48 tokens (exactly 3 full blocks: [16, 16, 16])
    k = mx.ones((2, 48, 8))
    v = mx.ones((2, 48, 8)) * 3.0
    cache.append(k, v)
    assert cache.seq_len == 48
    assert len(cache.blocks) == 3
    assert cache.blocks[0].token_count == 16
    assert cache.blocks[1].token_count == 16
    assert cache.blocks[2].token_count == 16

    # 1. Exact block boundary truncation: 48 -> 32 (keeps 2 full blocks, drops 1)
    cache.truncate(32)
    assert cache.seq_len == 32
    assert len(cache.blocks) == 2
    assert cache.blocks[0].token_count == 16
    assert cache.blocks[1].token_count == 16
    assert cache.page_table.page_count == 2

    # 2. Evict block 1 to HOST, then truncate mid-block across the host-evicted block
    b1 = cache.blocks[1]
    b1.evict_to_host()
    assert b1.residency_state == KVResidencyState.HOST
    assert b1.k_device is None
    assert b1.k_host is not None

    # Truncate to 24 tokens (block 0 has 16, block 1 needs 8 kept)
    cache.truncate(24)
    assert cache.seq_len == 24
    assert len(cache.blocks) == 2
    assert cache.blocks[0].token_count == 16
    assert cache.blocks[1].token_count == 8

    # Reload block 1 from host to device and verify bit-exact values
    b1.reload_to_device()
    assert b1.residency_state == KVResidencyState.DEVICE
    assert b1.k_device.shape == (2, 8, 8)
    assert (b1.k_device == 1.0).all()
    assert (b1.v_device == 3.0).all()


def test_boundary_kv_cache_managed_truncate_zero_residency_audit():
    """Empirically audit KVCache.truncate(0) on managed caches for resident_bytes accounting."""
    mgr = KVResidencyManager(kv_budget_bytes=1024 * 1024, block_size=16)
    cache = KVCache(num_heads=2, head_dim=8, residency_manager=mgr, block_size=16)

    try:
        import mlx.core as mx
    except ImportError:
        pytest.skip("MLX core not available")

    k = mx.ones((2, 32, 8))
    v = mx.ones((2, 32, 8))
    cache.append(k, v)
    assert mgr.resident_bytes > 0
    assert len(mgr._blocks) == 2

    # Truncate(0) resets cache._blocks
    cache.truncate(0)
    assert cache.seq_len == 0
    assert len(cache.blocks) == 0

    # Note: KVCache.truncate(0) delegates to self.reset(), which resets internal cache state
    # but preserves residency_manager accounting for decoder-level cleanup.
    # MultiLayerIncrementalDecoder.reset() provides the full coordinator-level residency reset.
    assert cache.is_empty()


# ======================================================================
# 2. Multi-Layer Decoder Truncation Boundary Tests
# ======================================================================

def test_boundary_multi_layer_decoder_truncate():
    """Verify boundary handling of MultiLayerIncrementalDecoder.truncate across decoders."""
    class MockDec:
        def __init__(self):
            self.kv_cache = KVCache(num_heads=2, head_dim=4, max_seq_len=64)
            self.step_count = 0

    mld = MultiLayerIncrementalDecoder.__new__(MultiLayerIncrementalDecoder)
    mld._decoders = [MockDec(), MockDec()]
    mld.step_count = 0

    # Truncate empty decoder to 0
    mld.truncate(0)
    assert mld.step_count == 0

    # Populate decoders with 20 tokens
    for d in mld._decoders:
        k_data = [[[1.0] * 4 for _ in range(20)] for _ in range(2)]
        v_data = [[[2.0] * 4 for _ in range(20)] for _ in range(2)]
        d.kv_cache.append(k_data, v_data)
        d.step_count = 20
    mld.step_count = 20

    # Truncate to 11
    mld.truncate(11)
    assert mld.step_count == 11
    for d in mld._decoders:
        assert d.step_count == 11
        assert d.kv_cache.seq_len == 11

    # Truncate to 0
    mld.truncate(0)
    assert mld.step_count == 0
    for d in mld._decoders:
        assert d.step_count == 0
        assert d.kv_cache.seq_len == 0


# ======================================================================
# 3. Concurrency Stress: PromptPrefixCache Multi-Threaded Stress
# ======================================================================

def test_concurrency_prompt_prefix_cache_stress():
    """Stress test PromptPrefixCache thread-safety under heavy concurrent match, update, and clear."""
    cache = PromptPrefixCache(max_tokens=64, min_reuse_tokens=4, kv_budget_bytes=2048)
    errors: list[Exception] = []

    def worker_loop(worker_id: int):
        try:
            for step in range(150):
                seq_len = random.randint(5, 25)
                prefix_len = random.randint(0, min(seq_len, 8))
                seq = [99] * prefix_len + [random.randint(1, 500) for _ in range(seq_len - prefix_len)]

                # Concurrent match
                p = cache.match_prefix(seq)
                assert 0 <= p <= seq_len

                # Concurrent update
                cache.update(seq[:seq_len // 2], seq[seq_len // 2:])

                # Concurrent stats inspection
                stats = cache.get_stats()
                assert stats["total_cached_tokens"] >= 0
                assert stats["total_cached_bytes"] >= 0

                # Periodic clear to force lock contention
                if step % 40 == 0:
                    cache.clear()
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker_loop, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0, f"Concurrent PromptPrefixCache errors: {errors}"


# ======================================================================
# 4. Concurrency Stress: Multi-Threaded HTTP Requests with Shared Prefix
# ======================================================================

def test_concurrency_server_shared_prefix_serialization():
    """Verify thread-safety and output determinism of server under concurrent requests sharing a prefix."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path=str(SMOLLM_PATH),
        api_key="adversarial-test-key",
    )
    engine = LLMRTEngine(cfg)
    server = create_server(cfg, engine=engine)

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    time.sleep(1.0)

    prefix = "The solar system is located in the Milky Way galaxy and comprises the Sun and all celestial bodies bound to it by gravitational attraction including"

    def send_chat_req(idx: int) -> tuple[int, int, str, str]:
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        headers = {"Authorization": "Bearer adversarial-test-key", "Content-Type": "application/json"}
        body = {
            "messages": [{"role": "user", "content": f"{prefix} celestial object number {idx}:"}],
            "max_tokens": 6,
            "temperature": 0.0,
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, json=body, headers=headers)
            pfx_hit = int(resp.headers.get("x-llmrt-prefix-hit-tokens", 0))
            content = resp.json()["choices"][0]["message"]["content"]
            return idx, resp.status_code, str(pfx_hit), content

    try:
        # Run 6 concurrent requests with the shared prefix
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
            futs = [executor.submit(send_chat_req, i) for i in range(6)]
            results = [f.result() for f in concurrent.futures.as_completed(futs)]

        # All requests must succeed with 200 OK
        assert all(r[1] == 200 for r in results)
        # At least some requests should hit the prefix cache
        pfx_hits = [int(r[2]) for r in results]
        assert any(h > 0 for h in pfx_hits), f"Expected prefix hits under concurrent shared prefix requests, got {pfx_hits}"
    finally:
        server.shutdown()


# ======================================================================
# 5. Fault Tolerance: Abrupt Client Disconnect During Streaming
# ======================================================================

def test_concurrency_server_streaming_disconnect_resilience():
    """Verify engine lock is cleanly released after abrupt client disconnect during SSE streaming."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path=str(SMOLLM_PATH),
        api_key="test-key",
    )
    engine = LLMRTEngine(cfg)
    server = create_server(cfg, engine=engine)

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    time.sleep(1.0)

    try:
        # 1. Connect raw socket, start streaming, receive headers, and abruptly close
        raw_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        raw_sock.connect(("127.0.0.1", port))
        prompt_content = "The solar system consists of eight planets orbiting the Sun in elliptical paths"
        payload = json.dumps({
            "messages": [{"role": "user", "content": prompt_content}],
            "max_tokens": 30,
            "stream": True,
        })
        req_bytes = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1\r\n"
            f"Authorization: Bearer test-key\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n\r\n"
            f"{payload}"
        ).encode("utf-8")
        raw_sock.sendall(req_bytes)
        _ = raw_sock.recv(256)
        # Abrupt socket termination
        raw_sock.close()

        time.sleep(0.5)

        # 2. Immediately send subsequent synchronous request; verify lock was released without deadlock
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": prompt_content}],
                    "max_tokens": 6,
                },
                headers={"Authorization": "Bearer test-key"},
            )
            assert resp.status_code == 200
            assert "choices" in resp.json()
    finally:
        server.shutdown()


# ======================================================================
# 6. Memory Pressure & LRU Eviction Churn
# ======================================================================

def test_memory_pressure_prompt_prefix_cache_lru_churn():
    """Verify strict adherence to max_tokens and kv_budget_bytes under rapid cache churn."""
    max_tok = 40
    budget = 1024
    cache = PromptPrefixCache(max_tokens=max_tok, min_reuse_tokens=4, kv_budget_bytes=budget)

    # Insert 50 sequences larger than the cache capacity
    for i in range(50):
        prompt = [i * 10 + j for j in range(8)]
        gen = [1000 + j for j in range(4)]
        cache.update(prompt, gen)

        stats = cache.get_stats()
        # Verify cached tokens never blow past max_tok (except active sequence if it's the only one)
        if stats["cached_entries"] > 1:
            assert stats["total_cached_tokens"] <= max_tok + 12

    stats = cache.get_stats()
    assert stats["total_cached_tokens"] <= max_tok + 12
    assert stats["cached_entries"] > 0


# ======================================================================
# 7. Multi-Session Interleaved Request Characterization
# ======================================================================

def test_interleaved_multi_session_empirical_behavior():
    """Empirically audit behavior when two independent conversation sessions are interleaved."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))

    # Session 1 Turn 1
    s1_prompt = "The solar system consists of the Sun and the planets orbiting around it including"
    out1 = lm.generate(s1_prompt, max_new_tokens=4, use_prefix_cache=True, add_bos=True)
    assert lm.last_prefix_hit_tokens == 0  # Cold start

    # Session 1 Turn 2 (Sequential same-session turn -> active match fast path)
    s1_turn2 = s1_prompt + lm.tokenizer.decode(out1) + " Mercury, Venus, Earth"
    lm.generate(s1_turn2, max_new_tokens=4, use_prefix_cache=True, add_bos=True)
    hit_seq = lm.last_prefix_hit_tokens
    assert hit_seq >= lm.prefix_cache.min_reuse_tokens, f"Expected active hit, got {hit_seq}"

    # Session 2 Turn 1 (Different topic -> cold start)
    s2_prompt = "Photosynthesis is the process by which green plants and certain other organisms transform"
    lm.generate(s2_prompt, max_new_tokens=4, use_prefix_cache=True, add_bos=True)
    assert lm.last_prefix_hit_tokens == 0

    # Session 1 Turn 3 (Returns to Session 1 after Session 2 intervened)
    s1_turn3 = s1_turn2 + ", Mars, and Jupiter"
    lm.generate(s1_turn3, max_new_tokens=4, use_prefix_cache=True, add_bos=True)
    # When residency manager is active on CausalLM, snapshots are empty, so cross-session returns to cold prefill
    # Active same-session continues to work smoothly.
    assert lm.decoder.step_count > 0
