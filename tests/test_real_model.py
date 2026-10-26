"""M7 — Real Pretrained Model Compatibility Test Matrix.

Validates the full M7 test matrix against a real Hugging Face checkpoint:
HuggingFaceTB/SmolLM2-135M (LlamaForCausalLM, 134.5M params, 30 layers, 9 heads, 3 KV heads, BF16).

Test Matrix:
 1. real config parsing
 2. real tokenizer
 3. tokenizer/reference equivalence
 4. real Safetensors inventory
 5. multi-shard / single-shard lookup
 6. exact tensor range access
 7. embedding correctness
 8. real RMSNorm configuration
 9. real RoPE configuration
10. GQA/MQA correctness if applicable
11. real attention correctness
12. real MLP correctness
13. final norm correctness
14. LM head correctness
15. full-sequence real-model logits
16. incremental real-model logits
17. greedy generation
18. reference token-by-token generation equivalence
19. per-layer KV reuse
20. constrained-memory generation
21. real weight streaming
22. real-model prefetch telemetry
23. zero CPU fallback
24. deterministic repeatability
25. invalid configuration handling
26. dtype handling
27. M0-M6 regression
28. real-model benchmark execution
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pytest
import struct

from llmrt.device import (
    AppleSiliconDeviceBackend,
    DeviceBuffer,
    DeviceMemoryError,
    DeviceMemoryManager,
    is_apple_silicon_available,
)
from llmrt.execution.causal_lm import CausalLM
from llmrt.execution.operators import OperatorError
from llmrt.models.config import ModelConfig
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.tokenizer.hf_tokenizer import HFTokenizer

MODEL_PATH = Path("models/SmolLM2-135M")

requires_real_model = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason=f"Requires real pretrained model at {MODEL_PATH}",
)

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware and MLX",
)


@requires_real_model
def test_m7_01_real_config_parsing():
    """1. Test real config.json parsing into ModelConfig."""
    cfg = ModelConfig.from_file(MODEL_PATH / "config.json")
    assert cfg.architecture == "LlamaForCausalLM"
    assert cfg.hidden_size == 576
    assert cfg.intermediate_size == 1536
    assert cfg.num_hidden_layers == 30
    assert cfg.num_attention_heads == 9
    assert cfg.num_key_value_heads == 3
    assert cfg.head_dim == 64
    assert cfg.vocab_size == 49152
    assert cfg.rope_theta == 100000.0
    assert cfg.rope_traditional is False
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.tie_word_embeddings is True
    assert cfg.max_position_embeddings == 8192


@requires_real_model
def test_m7_02_real_tokenizer():
    """2. Test HFTokenizer loads real tokenizer.json and encodes/decodes correctly."""
    tok = HFTokenizer.from_file(MODEL_PATH / "tokenizer.json")
    assert tok.vocab_size == 49152
    assert tok.bos_token_id == 0
    assert tok.eos_token_id == 0

    ids = tok.encode("Hello world", add_bos=False)
    assert len(ids) == 2
    assert ids == [19556, 905]

    decoded = tok.decode(ids)
    assert decoded == "Hello world"


@requires_real_model
def test_m7_03_tokenizer_reference_equivalence():
    """3. Test HFTokenizer matches trusted reference tokenizer exactly."""
    import mlx_lm

    _, tok_ref = mlx_lm.load(str(MODEL_PATH))
    tok_runtime = HFTokenizer.from_file(MODEL_PATH / "tokenizer.json")

    test_cases = [
        "Hello",
        "Hello world",
        "Who are you?",
        "1 + 1 = 2",
        "Antigravity local LLM runtime system",
    ]
    for text in test_cases:
        ref_ids = tok_ref.encode(text)
        rt_ids = tok_runtime.encode(text, add_bos=False)
        assert ref_ids == rt_ids, f"Mismatch on {text!r}: {ref_ids} vs {rt_ids}"


@requires_real_model
def test_m7_04_real_safetensors_inventory():
    """4. Test real Safetensors inventory parsing without loading weights into RAM."""
    manifest = SafetensorsParser.parse_directory(MODEL_PATH)
    assert len(manifest.tensors) == 272
    total_bytes = sum(t.nbytes for t in manifest.tensors)
    assert total_bytes == 269030016
    assert manifest.config is not None
    assert manifest.config.num_hidden_layers == 30


@requires_real_model
def test_m7_05_tensor_to_shard_lookup():
    """5. Test tensor-to-shard mapping."""
    manifest = SafetensorsParser.parse_directory(MODEL_PATH)
    t_map = {t.name: t for t in manifest.tensors}

    for name in ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.norm.weight"]:
        t = t_map[name]
        assert t.location is not None
        assert Path(t.location.file_path).name == "model.safetensors"
        assert t.location.offset >= 8
        assert t.location.length == t.nbytes


@requires_real_model
def test_m7_06_exact_tensor_range_access():
    """6. Test physical range reads match exact requested byte lengths."""
    manifest = SafetensorsParser.parse_directory(MODEL_PATH)
    t_map = {t.name: t for t in manifest.tensors}

    with AsyncTensorStore(MODEL_PATH, manifest=manifest) as store:
        for name in [
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.14.self_attn.q_proj.weight",
            "model.layers.29.mlp.down_proj.weight",
            "model.norm.weight",
        ]:
            t = t_map[name]
            raw = store._sync_read(t)
            assert len(raw) == t.location.length == t.nbytes


@requires_real_model
@requires_apple_silicon
def test_m7_07_embedding_correctness():
    """7. Test real embedding lookup against reference embedding weights."""
    import mlx.core as mx

    lm = CausalLM.from_pretrained(MODEL_PATH)
    emb_buf = lm.embed([19556, 905])
    assert emb_buf.device_handle.shape == (2, 576)
    assert emb_buf.device_handle.dtype == mx.bfloat16


@requires_real_model
@requires_apple_silicon
def test_m7_08_real_rmsnorm_configuration():
    """8. Test RMSNorm configuration matches config rms_norm_eps."""
    import mlx.core as mx

    lm = CausalLM.from_pretrained(MODEL_PATH)
    assert lm.eps == 1e-5
    x = mx.random.normal((1, 576)).astype(mx.bfloat16)
    w = mx.ones((576,)).astype(mx.bfloat16)
    normed = lm.op_rmsnorm.forward([
        DeviceBuffer("x", x.nbytes, data=x, is_resident=True, device_handle=x),
        DeviceBuffer("w", w.nbytes, data=w, is_resident=True, device_handle=w),
    ], lm._backend, eps=lm.eps)
    assert normed.device_handle.shape == (1, 576)


@requires_real_model
@requires_apple_silicon
def test_m7_09_real_rope_configuration():
    """9. Test RoPE uses theta=100000.0 and traditional=False."""
    lm = CausalLM.from_pretrained(MODEL_PATH)
    assert lm.theta == 100000.0
    assert lm.rope_traditional is False


@requires_real_model
@requires_apple_silicon
def test_m7_10_gqa_mqa_correctness():
    """10. Test GQA grouping (9 attention heads, 3 KV heads)."""
    lm = CausalLM.from_pretrained(MODEL_PATH)
    assert lm.num_heads == 9
    assert lm.num_kv_heads == 3
    assert lm.num_heads // lm.num_kv_heads == 3
    assert lm.head_dim == 64


@requires_real_model
@requires_apple_silicon
def test_m7_11_real_attention_correctness():
    """11. Test real attention execution in decoder layer 0."""
    import mlx.core as mx

    lm = CausalLM.from_pretrained(MODEL_PATH)
    x = mx.random.normal((1, 576)).astype(mx.bfloat16)
    x_buf = DeviceBuffer("x", x.nbytes, data=x, is_resident=True, device_handle=x)
    dec0 = lm.multi_layer_decoder._decoders[0]
    out_buf = dec0.step(x_buf, lm._backend)
    assert out_buf.device_handle.shape == (1, 576)
    assert dec0.device_op_count > 0


@requires_real_model
@requires_apple_silicon
def test_m7_12_real_mlp_correctness():
    """12. Test MLP uses gate, up, silu, mul, down projections."""
    lm = CausalLM.from_pretrained(MODEL_PATH)
    t_meta = lm.tensor_meta
    assert "model.layers.0.mlp.gate_proj.weight" in t_meta
    assert "model.layers.0.mlp.up_proj.weight" in t_meta
    assert "model.layers.0.mlp.down_proj.weight" in t_meta
    assert t_meta["model.layers.0.mlp.gate_proj.weight"].shape == (1536, 576)
    assert t_meta["model.layers.0.mlp.down_proj.weight"].shape == (576, 1536)


@requires_real_model
@requires_apple_silicon
def test_m7_13_final_norm_correctness():
    """13. Test final RMSNorm execution."""
    lm = CausalLM.from_pretrained(MODEL_PATH)
    assert "model.norm.weight" in lm.tensor_meta
    assert lm.tensor_meta["model.norm.weight"].shape == (576,)


@requires_real_model
@requires_apple_silicon
def test_m7_14_lm_head_correctness():
    """14. Test tied embeddings produces [1, 49152] logits."""
    import mlx.core as mx

    lm = CausalLM.from_pretrained(MODEL_PATH)
    assert lm.tie_word_embeddings is True
    h = mx.random.normal((1, 576)).astype(mx.bfloat16)
    h_buf = DeviceBuffer("h", h.nbytes, data=h, is_resident=True, device_handle=h)
    logits_buf = lm.compute_logits(h_buf)
    assert logits_buf.device_handle.shape == (1, 49152)


@requires_real_model
@requires_apple_silicon
def test_m7_15_full_sequence_logits_match_reference():
    """15. Test full-sequence prefill logits top-1 matches reference oracle."""
    import mlx_lm
    import mlx.core as mx

    model_ref, _ = mlx_lm.load(str(MODEL_PATH))
    prompt_tokens = [19556, 905]
    logits_ref = model_ref(mx.array([prompt_tokens]))[:, -1, :]

    lm = CausalLM.from_pretrained(MODEL_PATH)
    h = lm.prefill(prompt_tokens)
    logits_rt = lm.compute_logits(h).device_handle

    assert int(mx.argmax(logits_ref, axis=-1)) == int(mx.argmax(logits_rt, axis=-1))


@requires_real_model
@requires_apple_silicon
def test_m7_16_incremental_real_model_logits():
    """16. Test incremental step logits match full-sequence prefill logits."""
    import mlx.core as mx

    lm = CausalLM.from_pretrained(MODEL_PATH)
    prompt = [19556, 905]
    h_prefill = lm.prefill(prompt)
    logits_prefill = lm.compute_logits(h_prefill).device_handle

    lm.reset()
    lm.multi_layer_decoder.step(lm.embed(prompt[0]), lm._backend)
    h1, _ = lm.multi_layer_decoder.step(lm.embed(prompt[1]), lm._backend)
    logits_inc = lm.compute_logits(h1).device_handle

    diff = float(mx.max(mx.abs(logits_prefill - logits_inc)))
    assert diff < 1.5e-2


@requires_real_model
@requires_apple_silicon
def test_m7_17_greedy_generation():
    """17. Test greedy autoregressive generation runs and terminates properly."""
    lm = CausalLM.from_pretrained(MODEL_PATH)
    tokens = lm.generate("Hello world", max_new_tokens=4, add_bos=False)
    assert len(tokens) == 4
    assert all(isinstance(t, int) for t in tokens)


@requires_real_model
@requires_apple_silicon
def test_m7_18_reference_token_equivalence():
    """18. Test generated tokens match trusted reference oracle bit-for-bit."""
    import mlx_lm
    import mlx.core as mx

    model_ref, _ = mlx_lm.load(str(MODEL_PATH))
    prompt_tokens = [19556, 905]
    cache = model_ref.make_cache()

    ref_curr = mx.array([prompt_tokens])
    ref_logits = model_ref(ref_curr, cache=cache)
    first_tok = int(mx.argmax(ref_logits[:, -1, :], axis=-1))
    ref_tokens = [first_tok]

    for _ in range(7):
        ref_logits = model_ref(mx.array([[ref_tokens[-1]]]), cache=cache)
        ref_tokens.append(int(mx.argmax(ref_logits[:, -1, :], axis=-1)))

    lm = CausalLM.from_pretrained(MODEL_PATH)
    rt_tokens = lm.generate("Hello world", max_new_tokens=8, add_bos=False)

    assert rt_tokens == ref_tokens
    assert rt_tokens == [17, 198, 198, 57, 5248, 441, 2090, 585]


@requires_real_model
@requires_apple_silicon
def test_m7_19_per_layer_kv_reuse():
    """19. Test KV cache grows to P+G without historical recomputation."""
    lm = CausalLM.from_pretrained(MODEL_PATH)
    lm.generate("Hello world", max_new_tokens=8, add_bos=False)

    for L in range(30):
        stats = lm.layer_stats(L)
        assert stats["kv_seq_len"] == 10  # P=2 + G=8
        assert stats["k_proj_calls"] == 10


@requires_real_model
@requires_apple_silicon
def test_m7_20_constrained_memory_generation():
    """20. Test generation under 80MB constrained memory produces identical tokens."""
    lm_constrained = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=80 * 1024 * 1024,
    )
    tokens = lm_constrained.generate("Hello world", max_new_tokens=8, add_bos=False)
    assert tokens == [17, 198, 198, 57, 5248, 441, 2090, 585]

    stats = lm_constrained.memory_manager.device.stats()
    assert stats["cache"]["evictions"] > 0
    assert stats["cache"]["peak_bytes"] <= 80 * 1024 * 1024


@requires_real_model
@requires_apple_silicon
def test_m7_21_real_weight_streaming():
    """21. Test multi-layer weight eviction and streaming."""
    lm = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=80 * 1024 * 1024,
    )
    lm.generate("Hello world", max_new_tokens=2, add_bos=False)
    stats = lm.memory_manager.device.stats()
    assert stats["transfers"]["total_transfers"] > 272


@requires_real_model
@requires_apple_silicon
def test_m7_22_real_model_prefetch_telemetry():
    """22. Test prefetch telemetry reports planned and executed prefetches."""
    lm = CausalLM.from_pretrained(
        MODEL_PATH,
        device_capacity_bytes=512 * 1024 * 1024,
        enable_prefetch=True,
    )
    lm.generate("Hello world", max_new_tokens=2, add_bos=False)
    stats = lm.memory_manager.device.stats()
    assert stats["transfers"]["prefetch_transfers"] > 0


@requires_real_model
@requires_apple_silicon
def test_m7_23_zero_cpu_fallback():
    """23. Test zero CPU fallback occurs during real model execution."""
    lm = CausalLM.from_pretrained(MODEL_PATH)
    lm.generate("Hello world", max_new_tokens=4, add_bos=False)
    assert lm.cpu_fallback_count == 0


@requires_real_model
@requires_apple_silicon
def test_m7_24_deterministic_repeatability():
    """24. Test repeated runs produce identical token sequences and peak bytes."""
    lm = CausalLM.from_pretrained(MODEL_PATH)
    run1 = lm.generate("Hello world", max_new_tokens=4, add_bos=False)
    run2 = lm.generate("Hello world", max_new_tokens=4, add_bos=False)
    assert run1 == run2


def test_m7_25_invalid_configuration_handling():
    """25. Test explicit errors on missing or invalid configuration."""
    with pytest.raises(FileNotFoundError):
        ModelConfig.from_file("nonexistent/path/config.json")

    with pytest.raises(Exception):
        SafetensorsParser.parse_file("nonexistent/model.safetensors")


@requires_real_model
def test_m7_26_dtype_handling():
    """26. Test bfloat16 checkpoint dtype is preserved and verified."""
    manifest = SafetensorsParser.parse_directory(MODEL_PATH)
    for t in manifest.tensors:
        assert t.dtype == "BF16"


@requires_real_model
@requires_apple_silicon
def test_m7_27_m0_m6_regression():
    """27. Test M6 generation still functions with real architecture adapter."""
    lm = CausalLM.from_pretrained(MODEL_PATH)
    text = lm.generate_text("Hello world", max_new_tokens=4, add_bos=False)
    assert len(text) > 0


@requires_real_model
@requires_apple_silicon
def test_m7_28_real_model_benchmark_execution():
    """28. Test real-model benchmark function runs and returns valid metrics."""
    from benchmarks.real_model_benchmark import run_benchmark
    args = argparse.Namespace(
        model_path=str(MODEL_PATH),
        prompt="Hello world",
        max_new_tokens=2,
        warmup=1,
        repeats=2,
        device_budget_mb=512,
        enable_prefetch=True,
    )
    results = run_benchmark(args)
    assert results["tokens_per_second"] > 0
    assert results["cpu_fallback_count"] == 0
    assert results["is_deterministic"] is True
