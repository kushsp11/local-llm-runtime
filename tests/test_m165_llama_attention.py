"""M16.5 — Tests for Llama 3.2 3B Attention Operator Correctness with Real Model Weights."""
from __future__ import annotations

import math
from pathlib import Path
import mlx.core as mx
import pytest
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.models.materializer import TensorMaterializer
from llmrt.execution.page_table import KVPageTable, paged_attention
from llmrt.execution.kv_manager import KVBlock, KVResidencyState
from llmrt.execution.incremental import _rope_mlx
from llmrt.execution.segment import compute_llama_rope_freqs

LLAMA_PATH = Path("models/Llama-3.2-3B-Instruct")
requires_llama = pytest.mark.skipif(
    not LLAMA_PATH.exists(),
    reason="Requires Llama 3.2 3B model",
)


@requires_llama
def test_llama_attention_layer0_real_weights():
    """Verify layer 0 attention output with real weights and real inputs against pure MLX."""
    from mlx_lm import load
    pure_model, tokenizer = load(str(LLAMA_PATH))
    
    prompt = "Explain why memory-aware inference is useful"
    prompt_tokens = tokenizer.encode(prompt)
    x = mx.array([prompt_tokens])
    h = pure_model.model.embed_tokens(x)
    l0 = pure_model.model.layers[0]
    
    # 1. Norm
    norm1 = l0.input_layernorm(h)
    
    # 2. Pure MLX attention reference
    pure_attn_out = l0.self_attn(norm1)[0]
    
    # 3. Runtime attention execution using real weights
    manifest = SafetensorsParser.parse_directory(LLAMA_PATH)
    store = AsyncTensorStore(LLAMA_PATH, manifest=manifest)
    
    meta_q = next(t for t in manifest.tensors if t.name == "model.layers.0.self_attn.q_proj.weight")
    meta_k = next(t for t in manifest.tensors if t.name == "model.layers.0.self_attn.k_proj.weight")
    meta_v = next(t for t in manifest.tensors if t.name == "model.layers.0.self_attn.v_proj.weight")
    meta_o = next(t for t in manifest.tensors if t.name == "model.layers.0.self_attn.o_proj.weight")
    
    w_q = TensorMaterializer.to_mlx_array(meta_q, store.read_sync(meta_q))
    w_k = TensorMaterializer.to_mlx_array(meta_k, store.read_sync(meta_k))
    w_v = TensorMaterializer.to_mlx_array(meta_v, store.read_sync(meta_v))
    w_o = TensorMaterializer.to_mlx_array(meta_o, store.read_sync(meta_o))
    
    # Projections
    q = mx.matmul(norm1[0], w_q.T)
    k = mx.matmul(norm1[0], w_k.T)
    v = mx.matmul(norm1[0], w_v.T)
    
    S = len(prompt_tokens)
    H_q, H_kv, D = 24, 8, 128
    
    q_h = q.reshape(S, H_q, D).transpose(1, 0, 2)
    k_h = k.reshape(S, H_kv, D).transpose(1, 0, 2)
    v_h = v.reshape(S, H_kv, D).transpose(1, 0, 2)
    
    rope_scaling = {
        "factor": 32.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "llama3",
    }
    freqs = compute_llama_rope_freqs(D, 500000.0, rope_scaling)
    q_rot = _rope_mlx(q_h, offset=0, theta=500000.0, traditional=False, rope_freqs=freqs)
    k_rot = _rope_mlx(k_h, offset=0, theta=500000.0, traditional=False, rope_freqs=freqs)
    
    # Paged causal attention
    pt = KVPageTable(layer_idx=0)
    block = KVBlock("b0", 0, 0, 0, H_kv, D, S)
    block.token_count = S
    block.k_device = k_rot
    block.v_device = v_h
    block.residency_state = KVResidencyState.DEVICE
    pt.register_page(block)
    
    scale = 1.0 / math.sqrt(D)
    ctx_4d = paged_attention(q_rot[None, ...], pt, scale=scale, use_online_softmax=False)
    ctx = ctx_4d.squeeze(0).transpose(1, 0, 2).reshape(S, H_q * D)
    attn_out = mx.matmul(ctx, w_o.T)

    # Test A: Single-token decode attention (online softmax)
    pt_single = KVPageTable(layer_idx=0)
    b_single = KVBlock("b_single", 0, 0, 0, H_kv, D, 1)
    b_single.token_count = 1
    b_single.k_device = k_rot[:, :1, :]
    b_single.v_device = v_h[:, :1, :]
    b_single.residency_state = KVResidencyState.DEVICE
    pt_single.register_page(b_single)

    ctx_single_4d = paged_attention(q_rot[None, :, :1, :], pt_single, scale=scale, use_online_softmax=True)
    ctx_single = ctx_single_4d.squeeze(0).transpose(1, 0, 2).reshape(1, H_q * D)
    attn_out_single = mx.matmul(ctx_single, w_o.T)
    pure_single = pure_model.model.layers[0].self_attn(norm1[:, :1, :])[0]
    diff_single = mx.max(mx.abs(attn_out_single - pure_single)).item()
    assert diff_single <= 1e-4, f"Single-token decode attention diff {diff_single} exceeded threshold"

    # Test B: Final prompt position in chunked causal paged attention
    diff_final = mx.max(mx.abs(attn_out[-1] - pure_attn_out[-1])).item()
    assert diff_final <= 1e-4, f"Final prompt position attention diff {diff_final} exceeded threshold"

