"""Adversarial stress-test suite for Milestone 2 KV Cache Prefix Reuse."""
import pytest
from pathlib import Path
import mlx.core as mx

from llmrt.execution.kv_cache import KVCache, KVCacheError
from llmrt.execution.prefix_cache import PromptPrefixCache, common_prefix_length
from llmrt.execution.causal_lm import CausalLM

SMOLLM_PATH = Path("models/SmolLM2-135M")


def test_kv_cache_tensor_integrity_after_truncate():
    """Verify that KVCache.truncate keeps exact values and correctly appends new tokens."""
    cache = KVCache(num_heads=2, head_dim=4, max_seq_len=64)
    k1 = mx.array([[[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0]],
                   [[1.5, 1.5, 1.5, 1.5], [2.5, 2.5, 2.5, 2.5], [3.5, 3.5, 3.5, 3.5]]])
    v1 = k1 * 10.0
    cache.append(k1, v1)
    assert cache.seq_len == 3

    # Truncate to 2
    cache.truncate(2)
    assert cache.seq_len == 2
    assert cache._k.shape == (2, 2, 4)
    assert cache._v.shape == (2, 2, 4)
    # Check preserved values
    assert float(cache._k[0, 1, 0]) == 2.0
    assert float(cache._v[0, 1, 0]) == 20.0

    # Append 1 new token
    k2 = mx.array([[[9.0, 9.0, 9.0, 9.0]], [[9.5, 9.5, 9.5, 9.5]]])
    v2 = k2 * 10.0
    cache.append(k2, v2)
    assert cache.seq_len == 3
    assert cache._k.shape == (2, 3, 4)
    # Positions 0 and 1 should remain unchanged, position 2 should be the new token
    assert float(cache._k[0, 0, 0]) == 1.0
    assert float(cache._k[0, 1, 0]) == 2.0
    assert float(cache._k[0, 2, 0]) == 9.0
    assert float(cache._v[0, 2, 0]) == 90.0


def test_identical_prompt_capped_reuse_bit_exact():
    """Adversarial case: Repeated identical prompt (100% prefix match, >= 16 tokens).
    Verifies that capping reuse at N-1 still produces identical generation.
    """
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))
    prompt = "The quick brown fox jumps over the lazy dog repeatedly in the warm afternoon while the birds sing loudly in the green trees."

    prompt_tokens = lm.tokenizer.encode(prompt, add_bos=True)
    N = len(prompt_tokens)
    assert N > 16, f"Prompt should have > 16 tokens for test, got {N}"

    # Turn 1: Cold generation
    lm.clear_prefix_cache()
    lm.reset()
    out1 = lm.generate(prompt, max_new_tokens=8, use_prefix_cache=True, add_bos=True)

    # Turn 2: Exact same prompt with prefix cache active (reuse should be capped at N-1 tokens)
    out2 = lm.generate(prompt, max_new_tokens=8, use_prefix_cache=True, add_bos=True)

    assert lm.last_prefix_hit_tokens == N - 1
    assert lm.last_prefix_prefilled_tokens == 1
    assert out1 == out2, f"Outputs diverged on identical prompt!\nTurn1: {out1}\nTurn2: {out2}"


def test_divergent_branch_prompts():
    """Adversarial case: Prompts branch after sharing an initial common prefix (> 16 tokens)."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))
    base = "Deep neural networks are composed of multiple layers of mathematical operations and non-linear transformations that"
    branch_a = base + " process multi-channel visual images using 2D convolutional filter layers."
    branch_b = base + " process tokenized natural language text sequences using multi-head self-attention mechanisms."

    base_tokens = lm.tokenizer.encode(base, add_bos=True)
    assert len(base_tokens) >= 16, f"Base prefix must be >= 16 tokens, got {len(base_tokens)}"

    # Cold generation for branch B to establish ground truth
    lm.clear_prefix_cache()
    lm.reset()
    truth_b = lm.generate(branch_b, max_new_tokens=8, use_prefix_cache=False, add_bos=True)

    # Now run branch A first, then branch B with prefix caching
    lm.clear_prefix_cache()
    lm.reset()
    _ = lm.generate(branch_a, max_new_tokens=8, use_prefix_cache=True, add_bos=True)

    reused_b = lm.generate(branch_b, max_new_tokens=8, use_prefix_cache=True, add_bos=True)

    # Branch B must reuse the base prefix and yield bit-exact results
    assert lm.last_prefix_hit_tokens >= len(base_tokens)
    assert reused_b == truth_b, f"Branch B diverged under prefix reuse!\nReused: {reused_b}\nTruth:  {truth_b}"


def test_prefix_shorter_than_min_reuse():
    """Adversarial case: Common prefix is strictly below min_reuse_tokens."""
    if not SMOLLM_PATH.exists():
        pytest.skip(f"Requires {SMOLLM_PATH}")

    lm = CausalLM.from_pretrained(str(SMOLLM_PATH))
    prompt1 = "Short prefix Hello world this is test one"
    prompt2 = "Short prefix Goodbye everyone this is test two"

    lm.clear_prefix_cache()
    lm.reset()
    _ = lm.generate(prompt1, max_new_tokens=4, use_prefix_cache=True, add_bos=True)
    _ = lm.generate(prompt2, max_new_tokens=4, use_prefix_cache=True, add_bos=True)

    # Prefix was only "Short prefix " (approx 3 tokens < min_reuse_tokens 16)
    assert lm.last_prefix_hit_tokens == 0
    assert lm.last_prefix_hit_ratio == 0.0
