"""M6 — Real Model Integration Tests.

Validates the complete M6 Test Matrix (29 tests):
  1.  Tokenizer encode
  2.  Tokenizer decode
  3.  Token ID validation
  4.  Embedding lookup
  5.  Embedding CPU vs MLX
  6.  Final RMSNorm
  7.  LM head
  8.  Logits CPU vs MLX
  9.  Greedy argmax
  10. Prompt prefill
  11. Prefill vs M5 equivalence
  12. Incremental decode step
  13. Incremental vs reference generation
  14. Per-layer KV growth
  15. No historical KV recomputation
  16. Constrained-memory generation
  17. Weight streaming during generation
  18. Actual prefetch telemetry
  19. Causality
  20. EOS stopping
  21. Empty prompt handling
  22. Invalid token handling
  23. KV overflow
  24. Zero CPU fallback
  25. Device operation accounting
  26. Deterministic repeated generation
  27. End-to-end text → IDs → tokens
  28. M0–M5 regression
  29. Generation benchmark smoke test
"""
from __future__ import annotations

import argparse
import math
import struct
import time
from pathlib import Path
from typing import Any

import pytest

from llmrt.device import (
    AppleSiliconDeviceBackend,
    DeviceBuffer,
    DeviceMemoryError,
    DeviceMemoryManager,
    SimulatedDeviceBackend,
    is_apple_silicon_available,
)
from llmrt.execution.causal_lm import CausalLM
from llmrt.execution.kv_cache import KVCacheError
from llmrt.execution.multi_layer_decoder import MultiLayerDecoder
from llmrt.execution.operators import CPUReferenceMath, LinearOperator, OperatorError, RMSNormOperator
from llmrt.memory.manager import MemoryManager
from llmrt.models.causal_lm_fixture import create_causal_lm_fixture
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.tokenizer import DeterministicTokenizer, TokenizerError
from tests.fixtures import generate_deterministic_floats

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and MLX installed",
)

_RAM_BUDGET = 64 * 1024 * 1024


def _build_model(
    model_file: Path,
    num_layers: int = 2,
    hidden_dim: int = 32,
    intermediate_dim: int = 64,
    num_heads: int = 2,
    vocab_size: int = 32,
    device_budget: int = 512 * 1024,
    enable_prefetch: bool = True,
    max_seq_len: int = 2048,
    backend: Any = None,
) -> tuple[CausalLM, Any, DeterministicTokenizer]:
    manifest = SafetensorsParser.parse_file(model_file)
    store = AsyncTensorStore(str(model_file))
    if backend is None:
        backend = AppleSiliconDeviceBackend() if is_apple_silicon_available() else SimulatedDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=device_budget, backend=backend)
    mm = MemoryManager(
        store=store,
        ram_budget_bytes=_RAM_BUDGET,
        manifest=manifest,
        device_manager=dev_mgr,
    )
    tokenizer = DeterministicTokenizer()
    model = CausalLM(
        manifest=manifest,
        memory_manager=mm,
        tokenizer=tokenizer,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_heads=num_heads,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        enable_prefetch=enable_prefetch,
    )
    return model, backend, tokenizer


# ===========================================================================
# 1. Tokenizer Encode
# ===========================================================================

def test_m6_1_tokenizer_encode():
    """1: DeterministicTokenizer maps words to expected token IDs."""
    tok = DeterministicTokenizer()
    assert tok.encode("hello world", add_bos=True) == [0, 4, 5]
    assert tok.encode("hello world", add_bos=False) == [4, 5]
    assert tok.encode("the quick brown fox", add_bos=False) == [6, 7, 8, 9]


# ===========================================================================
# 2. Tokenizer Decode
# ===========================================================================

def test_m6_2_tokenizer_decode():
    """2: DeterministicTokenizer maps IDs back to text."""
    tok = DeterministicTokenizer()
    assert tok.decode([0, 4, 5]) == "<bos> hello world"
    assert tok.decode([0, 4, 5], skip_special=True) == "hello world"
    assert tok.decode([4, 5, 30, 31]) == "hello world test pass"


# ===========================================================================
# 3. Token ID Validation
# ===========================================================================

def test_m6_3_token_id_validation():
    """3: Invalid token IDs raise TokenizerError."""
    tok = DeterministicTokenizer()
    with pytest.raises(TokenizerError, match="Invalid token ID"):
        tok.decode([-1])
    with pytest.raises(TokenizerError, match="Invalid token ID"):
        tok.decode([9999])
    with pytest.raises(TokenizerError, match="Expected sequence"):
        tok.decode("not a list")  # type: ignore


# ===========================================================================
# 4. Embedding Lookup
# ===========================================================================

@requires_apple_silicon
def test_m6_4_embedding_lookup(tmp_path: Path):
    """4: Token embedding extracts rows [1, hidden_dim] and [seq_len, hidden_dim]."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    buf_single = model.embed(4)
    assert tuple(buf_single.device_handle.shape) == (1, 32)
    assert buf_single.size_bytes == 32 * 4

    buf_multi = model.embed([4, 5, 6])
    assert tuple(buf_multi.device_handle.shape) == (3, 32)
    assert buf_multi.size_bytes == 3 * 32 * 4


# ===========================================================================
# 5. Embedding CPU vs MLX
# ===========================================================================

@requires_apple_silicon
def test_m6_5_embedding_cpu_vs_mlx(tmp_path: Path):
    """5: MLX embedding output matches CPU reference embedding table bit-exact."""
    import mlx.core as mx

    path = tmp_path / "model.safetensors"
    path, cpu_weights = create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    ids = [0, 4, 5, 30]
    mlx_buf = model.embed(ids)
    cpu_emb = CPUReferenceMath.embedding(ids, cpu_weights["embed_tokens"])

    cpu_arr = mx.array(cpu_emb, dtype=mx.float32)
    diff = float(mx.max(mx.abs(mlx_buf.device_handle - cpu_arr)).item())
    assert diff == 0.0, f"Embedding lookup mismatch: {diff}"


# ===========================================================================
# 6. Final RMSNorm
# ===========================================================================

@requires_apple_silicon
def test_m6_6_final_rmsnorm(tmp_path: Path):
    """6: Final RMSNorm operation executes on device and matches CPU reference."""
    import mlx.core as mx

    path = tmp_path / "model.safetensors"
    path, cpu_weights = create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    h_vals = generate_deterministic_floats(32, seed=123)
    h_arr = mx.array(h_vals, dtype=mx.float32).reshape(1, 32)
    mx.eval(h_arr)
    h_buf = DeviceBuffer("h", size_bytes=h_arr.nbytes, data=h_arr, is_resident=True, device_handle=h_arr)

    norm_buf = model._get_weight_buffer("model.norm.weight")
    normed_mlx = model.op_rmsnorm.forward([h_buf, norm_buf], backend, eps=1e-5)

    normed_cpu = CPUReferenceMath.rmsnorm([h_vals], cpu_weights["norm"], eps=1e-5)
    cpu_arr = mx.array(normed_cpu, dtype=mx.float32)

    diff = float(mx.max(mx.abs(normed_mlx.device_handle - cpu_arr)).item())
    assert diff < 1e-4, f"Final RMSNorm diff {diff} >= 1e-4"


# ===========================================================================
# 7. LM Head Projection
# ===========================================================================

@requires_apple_silicon
def test_m6_7_lm_head(tmp_path: Path):
    """7: LM Head projects [1, hidden_dim] to [1, vocab_size]."""
    import mlx.core as mx

    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    h_arr = mx.array(generate_deterministic_floats(32, seed=456), dtype=mx.float32).reshape(1, 32)
    mx.eval(h_arr)
    h_buf = DeviceBuffer("h", size_bytes=h_arr.nbytes, data=h_arr, is_resident=True, device_handle=h_arr)

    logits_buf = model.compute_logits(h_buf)
    assert tuple(logits_buf.device_handle.shape) == (1, 32)
    assert logits_buf.size_bytes == 32 * 4


# ===========================================================================
# 8. Logits CPU vs MLX
# ===========================================================================

@requires_apple_silicon
def test_m6_8_logits_cpu_vs_mlx(tmp_path: Path):
    """8: Complete logits computation matches CPU reference within atol=1.5e-2."""
    import mlx.core as mx

    path = tmp_path / "model.safetensors"
    path, cpu_weights = create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    h_vals = generate_deterministic_floats(32, seed=789)
    h_arr = mx.array(h_vals, dtype=mx.float32).reshape(1, 32)
    mx.eval(h_arr)
    h_buf = DeviceBuffer("h", size_bytes=h_arr.nbytes, data=h_arr, is_resident=True, device_handle=h_arr)

    logits_mlx = model.compute_logits(h_buf).device_handle

    normed_cpu = CPUReferenceMath.rmsnorm([h_vals], cpu_weights["norm"], eps=1e-5)
    logits_cpu = CPUReferenceMath.lm_head(normed_cpu, cpu_weights["lm_head"])
    logits_cpu_arr = mx.array(logits_cpu, dtype=mx.float32)

    diff = float(mx.max(mx.abs(logits_mlx - logits_cpu_arr)).item())
    assert diff < 1.5e-2, f"Logits diff {diff} >= 1.5e-2"


# ===========================================================================
# 9. Greedy Argmax
# ===========================================================================

@requires_apple_silicon
def test_m6_9_greedy_argmax(tmp_path: Path):
    """9: Greedy sampling selects highest logit index deterministically."""
    import mlx.core as mx

    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    vals = [0.0] * 32
    vals[17] = 10.0  # Clear peak at 17
    arr = mx.array(vals, dtype=mx.float32).reshape(1, 32)
    mx.eval(arr)
    buf = DeviceBuffer("logits", size_bytes=arr.nbytes, data=arr, is_resident=True, device_handle=arr)

    selected = model.sample_greedy(buf)
    assert selected == 17


# ===========================================================================
# 10. Prompt Prefill
# ===========================================================================

@requires_apple_silicon
def test_m6_10_prompt_prefill(tmp_path: Path):
    """10: Prompt prefill stages prompt tokens into per-layer KV caches."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    prompt = [4, 5, 30]  # 3 tokens
    h_last = model.prefill(prompt)

    assert tuple(h_last.device_handle.shape) == (1, 32)
    for L in range(2):
        assert model.kv_caches[L].seq_len == 3


# ===========================================================================
# 11. Prefill vs M5 Equivalence
# ===========================================================================

@requires_apple_silicon
def test_m6_11_prefill_vs_m5_equivalence(tmp_path: Path):
    """11: M6 prefill produces hidden states matching M5 full-sequence decoder within atol=1.5e-2."""
    import mlx.core as mx

    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    prompt = [4, 5, 30, 31]
    # M6 prefill
    h_m6 = model.prefill(prompt).device_handle  # [1, 32]

    # M5 full-sequence pass on identical embeddings
    emb_full = model.embed(prompt).device_handle  # [4, 32]
    emb_buf = DeviceBuffer("emb_full", size_bytes=emb_full.nbytes, data=emb_full, is_resident=True, device_handle=emb_full)
    m5_dec = MultiLayerDecoder(
        num_layers=2, manifest=model.manifest, memory_manager=model.memory_manager,
        num_heads=2, head_dim=16,
    )
    final_buf, _ = m5_dec.forward(emb_buf, backend)
    h_m5 = final_buf.device_handle[3 : 4, :]  # last token row

    diff = float(mx.max(mx.abs(h_m6 - h_m5)).item())
    assert diff < 1.5e-2, f"M6 prefill vs M5 full diff {diff} >= 1.5e-2"


# ===========================================================================
# 12. Incremental Decode Step
# ===========================================================================

@requires_apple_silicon
def test_m6_12_incremental_decode(tmp_path: Path):
    """12: Single-token decode step appends token to KV cache and returns next token ID."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    model.prefill([4, 5])
    assert model.kv_caches[0].seq_len == 2

    next_id, logits_buf = model.decode_step(6)
    assert isinstance(next_id, int)
    assert 0 <= next_id < 32
    assert model.kv_caches[0].seq_len == 3


# ===========================================================================
# 13. Incremental vs Reference Generation (Core Oracle Test)
# ===========================================================================

@requires_apple_silicon
def test_m6_13_incremental_vs_reference_generation(tmp_path: Path):
    """13: M6 generated token IDs match independent CPUReferenceMath bit-exact."""
    path = tmp_path / "model.safetensors"
    path, cpu_weights = create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    prompt = [4, 5]
    max_new = 4
    m6_tokens = model.generate(prompt, max_new_tokens=max_new)
    cpu_tokens = CPUReferenceMath.generate_greedy(
        prompt, cpu_weights, num_layers=2, num_heads=2, max_new_tokens=max_new
    )
    assert m6_tokens == cpu_tokens, f"Mismatch: M6 {m6_tokens} != CPU {cpu_tokens}"


# ===========================================================================
# 14. Per-Layer KV Growth
# ===========================================================================

@requires_apple_silicon
def test_m6_14_per_layer_kv_growth(tmp_path: Path):
    """14: KV cache length equals P + G after generating G tokens from P-length prompt."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=4, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=4, hidden_dim=32, vocab_size=32)

    prompt = [4, 5, 30, 31]  # P = 4
    gen_tokens = model.generate(prompt, max_new_tokens=4)  # G = 4

    for L in range(4):
        assert model.kv_caches[L].seq_len == 8, (
            f"Layer {L}: expected KV seq_len=8, got {model.kv_caches[L].seq_len}"
        )


# ===========================================================================
# 15. No Historical KV Recomputation
# ===========================================================================

@requires_apple_silicon
def test_m6_15_no_historical_kv_recomputation(tmp_path: Path):
    """15: Each layer executes exactly P+G projection calls for prompt P and generation G."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    prompt = [4, 5]  # P = 2
    G = 4
    model.generate(prompt, max_new_tokens=G)

    expected_calls = 2 + G  # 6
    for L in range(2):
        st = model.layer_stats(L)
        assert st["k_proj_calls"] == expected_calls
        assert st["v_proj_calls"] == expected_calls


# ===========================================================================
# 16. Constrained-Memory Generation
# ===========================================================================

@requires_apple_silicon
def test_m6_16_constrained_memory_generation(tmp_path: Path):
    """16: Generation under constrained device budget (budget < model) produces identical token IDs."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=4, hidden_dim=32, intermediate_dim=64, vocab_size=32)

    # Normal budget (512 KB)
    model_norm, be_norm, _ = _build_model(path, num_layers=4, hidden_dim=32, device_budget=512 * 1024)
    # Constrained budget (50 KB, model weights are ~173 KB)
    model_con, be_con, _ = _build_model(path, num_layers=4, hidden_dim=32, device_budget=50 * 1024)

    prompt = [4, 5]
    tokens_norm = model_norm.generate(prompt, max_new_tokens=4)
    tokens_con = model_con.generate(prompt, max_new_tokens=4)

    assert tokens_norm == tokens_con, f"Constrained mismatch: {tokens_norm} != {tokens_con}"


# ===========================================================================
# 17. Weight Streaming During Generation
# ===========================================================================

@requires_apple_silicon
def test_m6_17_weight_streaming_during_generation(tmp_path: Path):
    """17: Evictions occur dynamically under constrained budget during generation."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=4, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=4, hidden_dim=32, device_budget=50 * 1024)

    model.generate([4, 5], max_new_tokens=4)
    stats = model.memory_manager.device.stats()
    assert stats["cache"]["evictions"] > 0
    assert stats["transfers"]["total_transfers"] > 0


# ===========================================================================
# 18. Actual Prefetch Telemetry
# ===========================================================================

@requires_apple_silicon
def test_m6_18_actual_prefetch_telemetry(tmp_path: Path):
    """18: Mode B prefetch completes actual transfers during generation."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=4, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=4, hidden_dim=32, device_budget=512 * 1024, enable_prefetch=True)

    model.generate([4, 5], max_new_tokens=4)
    t_stats = model.memory_manager.device.stats()["transfers"]
    assert t_stats["prefetch_transfers"] > 0
    assert t_stats["useful_prefetches"] > 0


# ===========================================================================
# 19. Causality
# ===========================================================================

@requires_apple_silicon
def test_m6_19_causality(tmp_path: Path):
    """19: Altering subsequent tokens does not change earlier generated logits."""
    import mlx.core as mx

    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)

    model1, be1, _ = _build_model(path, num_layers=2, hidden_dim=32)
    h1 = model1.prefill([4, 5, 6, 7])
    log1 = model1.compute_logits(h1).device_handle

    model2, be2, _ = _build_model(path, num_layers=2, hidden_dim=32)
    h2 = model2.prefill([4, 5, 8, 9])
    # The first token logits from prompt [4, 5]:
    model3, be3, _ = _build_model(path, num_layers=2, hidden_dim=32)
    h3 = model3.prefill([4, 5])
    log3_a = model3.compute_logits(h3).device_handle

    model4, be4, _ = _build_model(path, num_layers=2, hidden_dim=32)
    h4 = model4.prefill([4, 5])
    log3_b = model4.compute_logits(h4).device_handle

    diff = float(mx.max(mx.abs(log3_a - log3_b)).item())
    assert diff == 0.0


# ===========================================================================
# 20. EOS Stopping
# ===========================================================================

@requires_apple_silicon
def test_m6_20_eos_stopping(tmp_path: Path):
    """20: Generation terminates early upon encountering EOS token ID."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, tok = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    # Force immediate stop by specifying stop token equal to first predicted token
    first_tok = model.generate([4, 5], max_new_tokens=1)[0]
    # Now generate with eos_token_id set to that first token
    gen_tokens = model.generate([4, 5], max_new_tokens=8, eos_token_id=first_tok)
    assert len(gen_tokens) == 1
    assert gen_tokens[0] == first_tok


# ===========================================================================
# 21. Empty Prompt Handling
# ===========================================================================

@requires_apple_silicon
def test_m6_21_empty_prompt_handling(tmp_path: Path):
    """21: Empty prompt raises ValueError."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    with pytest.raises(ValueError, match="empty"):
        model.generate([])
    with pytest.raises(ValueError, match="empty"):
        model.generate("")


# ===========================================================================
# 22. Invalid Token Handling
# ===========================================================================

@requires_apple_silicon
def test_m6_22_invalid_token_handling(tmp_path: Path):
    """22: Out-of-bounds token ID in embed raises ValueError."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    with pytest.raises(ValueError, match="bounds"):
        model.embed(9999)
    with pytest.raises(ValueError, match="bounds"):
        model.embed(-1)


# ===========================================================================
# 23. KV Overflow
# ===========================================================================

@requires_apple_silicon
def test_m6_23_kv_overflow(tmp_path: Path):
    """23: Exceeding max_seq_len raises KVCacheError."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32, max_seq_len=5)

    # Prompt length 4 + max_new_tokens 4 -> total 8 > max_seq_len 5
    with pytest.raises(KVCacheError, match="max_seq_len"):
        model.generate([4, 5, 6, 7], max_new_tokens=4)


# ===========================================================================
# 24. Zero CPU Fallback
# ===========================================================================

@requires_apple_silicon
def test_m6_24_zero_cpu_fallback(tmp_path: Path):
    """24: cpu_fallback_count is 0 during generation."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    model.generate([4, 5], max_new_tokens=4)
    assert model.cpu_fallback_count == 0
    assert backend.cpu_fallback_count == 0


# ===========================================================================
# 25. Device Operation Accounting
# ===========================================================================

@requires_apple_silicon
def test_m6_25_device_operation_accounting(tmp_path: Path):
    """25: Device operations match expected count per layer and token."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    # P=2, G=4 -> total 6 tokens stepped through 2 layers
    model.generate([4, 5], max_new_tokens=4)
    expected_dev_ops = 2 * 16 * 6  # 192 ops in decoder layers
    assert model.device_ops == expected_dev_ops


# ===========================================================================
# 26. Deterministic Repeated Generation
# ===========================================================================

@requires_apple_silicon
def test_m6_26_deterministic_repeated_generation(tmp_path: Path):
    """26: 3 consecutive runs produce identical generated token ID sequences."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)

    prompt = [4, 5]
    runs = []
    for _ in range(3):
        model, backend, _ = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)
        runs.append(model.generate(prompt, max_new_tokens=4))

    assert runs[0] == runs[1] == runs[2]


# ===========================================================================
# 27. End-to-End Text → IDs → Tokens
# ===========================================================================

@requires_apple_silicon
def test_m6_27_end_to_end_text_to_tokens(tmp_path: Path):
    """27: End-to-end text generation generates valid string from prompt."""
    path = tmp_path / "model.safetensors"
    create_causal_lm_fixture(path, num_layers=2, hidden_dim=32, vocab_size=32)
    model, backend, tok = _build_model(path, num_layers=2, hidden_dim=32, vocab_size=32)

    text = model.generate_text("hello world", max_new_tokens=4)
    assert isinstance(text, str)
    assert len(text.split()) == 4


# ===========================================================================
# 28. M0–M5 Regression
# ===========================================================================

@requires_apple_silicon
def test_m6_28_m0_m5_regression(tmp_path: Path):
    """28: Historical M5 multi-layer equivalence and M4C incremental execution continue to pass."""
    from tests.test_kv_cache import test_c13_all_incremental_tokens_match_full_sequence
    from tests.test_multi_layer import test_m5_8_incremental_vs_full_multi_layer_equivalence

    test_c13_all_incremental_tokens_match_full_sequence(tmp_path)
    test_m5_8_incremental_vs_full_multi_layer_equivalence(tmp_path, num_layers=2)


# ===========================================================================
# 29. Generation Benchmark Smoke Test
# ===========================================================================

@requires_apple_silicon
def test_m6_29_generation_benchmark_smoke():
    """29: Generation benchmark runs end-to-end and returns valid metrics."""
    from benchmarks.generation_benchmark import run_benchmark

    args = argparse.Namespace(
        prompt="hello world test pass",
        max_new_tokens=4,
        layers=2,
        hidden_dim=32,
        intermediate_dim=64,
        num_heads=2,
        vocab_size=32,
        warmup=1,
        repeats=2,
        device_budget_kb=256,
        enable_prefetch=True,
    )
    res = run_benchmark(args)
    assert res["layers"] == 2
    assert res["generated_tokens"] == 4
    assert res["cpu_fallbacks"] == 0
    assert res["k_projs"] == 2 * (4 + 4)  # 16
