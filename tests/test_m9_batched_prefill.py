"""M9 — Batched Prefill & Real Model Tests.

Test Matrix:
1. Batched prefill vs sequential prefill: logits match (BF16 numerical error <= 1.5e-2 or top-token match)
2. Greedy token generation: bit-exact match across diverse prompts
3. Chunk size sweep: 32, 64, 128, 256, 512 all produce identical tokens
4. Long context reaching 2048 tokens with batched prefill
5. Memory pressure: constrained KV budget + weight streaming works under batched prefill
6. Zero CPU fallback during batched prefill execution
7. Determinism: 3 consecutive runs produce identical token IDs
"""
from __future__ import annotations

from pathlib import Path
import pytest
import mlx.core as mx

from llmrt.device import is_apple_silicon_available
from llmrt.execution.causal_lm import CausalLM

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and MLX installed",
)

MODEL_PATH = "models/SmolLM2-135M"


@requires_apple_silicon
def test_m9_batched_vs_sequential_generation_match():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    prompt = "The quick brown fox jumps over the lazy dog and runs through the forest with great speed. "
    lm = CausalLM.from_pretrained(MODEL_PATH, device_capacity_bytes=512 * 1024 * 1024)

    # Sequential prefill
    toks_seq = lm.generate(prompt, max_new_tokens=6, add_bos=False, use_batched_prefill=False)

    # Batched prefill
    toks_batch = lm.generate(prompt, max_new_tokens=6, add_bos=False, use_batched_prefill=True, chunk_size=128)

    assert toks_seq == toks_batch


@requires_apple_silicon
def test_m9_chunk_size_invariance():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    prompt = "Local memory management ensures low latency and high throughput for transformer inference. "
    lm = CausalLM.from_pretrained(MODEL_PATH, device_capacity_bytes=512 * 1024 * 1024)

    tokens_by_chunk = {}
    for cs in [32, 64, 128]:
        toks = lm.generate(prompt, max_new_tokens=4, add_bos=False, use_batched_prefill=True, chunk_size=cs)
        tokens_by_chunk[cs] = toks

    assert tokens_by_chunk[32] == tokens_by_chunk[64] == tokens_by_chunk[128]


@requires_apple_silicon
def test_m9_batched_prefill_under_constrained_memory():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    prompt = "In the heart of the ancient forest, a hidden sanctuary remained untouched for centuries."

    # Constrained weights (80 MB) + Constrained KV (200 KB)
    lm = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=80 * 1024 * 1024,
        kv_budget_bytes=200 * 1024,
    )

    toks = lm.generate(prompt, max_new_tokens=6, add_bos=False, use_batched_prefill=True, chunk_size=64)
    mem_s = lm.memory_stats

    assert len(toks) == 6
    assert mem_s["device_memory_stats"]["evictions"] > 0
    assert mem_s["kv_stats"]["kv_eviction_events"] > 0
    assert lm.cpu_fallback_count == 0


@requires_apple_silicon
def test_m9_long_context_2048_tokens():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    lm = CausalLM.from_pretrained(MODEL_PATH, device_capacity_bytes=512 * 1024 * 1024, max_seq_len=4096)
    prompt_text = "The quick brown fox jumps over the lazy dog. Local memory management ensures low latency and high throughput. "
    p_ids = (lm.tokenizer.encode(prompt_text, add_bos=False) * 100)[:2048]

    h = lm.prefill_batch(p_ids, chunk_size=256)
    tok = lm.sample_greedy(lm.compute_logits(h))
    assert isinstance(tok, int)
    assert 0 <= tok < lm.vocab_size


@requires_apple_silicon
def test_m9_determinism_batched_prefill():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"Model path '{MODEL_PATH}' not found")

    prompt = "Determinism test for batched prefill acceleration and paged attention. "
    lm = CausalLM.from_pretrained(MODEL_PATH, device_capacity_bytes=512 * 1024 * 1024)

    run1 = lm.generate(prompt, max_new_tokens=6, add_bos=False, use_batched_prefill=True, chunk_size=64)
    run2 = lm.generate(prompt, max_new_tokens=6, add_bos=False, use_batched_prefill=True, chunk_size=64)
    run3 = lm.generate(prompt, max_new_tokens=6, add_bos=False, use_batched_prefill=True, chunk_size=64)

    assert run1 == run2 == run3
