import mlx.core as mx
from llmrt.models.quantization import QuantizedWeight, resolve_quantization_meta, quantized_linear
from llmrt.models.config import ModelConfig


def test_resolve_quantization_meta_mxfp4():
    """Verify quantization meta extraction for models with mixed quantization (e.g. gpt-oss-20b-MXFP4-Q8)."""
    cfg = ModelConfig()
    cfg.extra["quantization"] = {
        "group_size": 32,
        "bits": 4,
        "mode": "mxfp4",
        "model.layers.0.self_attn.q_proj": {
            "group_size": 64,
            "bits": 8,
            "mode": "affine",
        },
    }

    # Expert layer should inherit top-level (32, 4, 'mxfp4')
    g_size, bits, mode = resolve_quantization_meta(
        "model.layers.0.mlp.experts.gate_proj.weight",
        meta_shape=(32, 2880, 360),
        meta_dtype="U32",
        scales_shape=(32, 2880, 90),
        manifest_config=cfg,
    )
    assert g_size == 32
    assert bits == 4
    assert mode == "mxfp4"

    # Attention layer should inherit specific override (64, 8, 'affine')
    g_size, bits, mode = resolve_quantization_meta(
        "model.layers.0.self_attn.q_proj.weight",
        meta_shape=(2880, 720),
        meta_dtype="U32",
        scales_shape=(2880, 45),
        manifest_config=cfg,
    )
    assert g_size == 64
    assert bits == 8
    assert mode == "affine"


def test_quantized_linear_mxfp4_execution():
    """Verify execution of quantized_linear with mode='mxfp4' and additive bias."""
    in_dim = 2880
    out_dim = 2880
    group_size = 32
    bits = 4

    # Pack weights and scales for 32 groups
    w = mx.zeros((out_dim, in_dim // (32 // bits)), dtype=mx.uint32)
    s = mx.ones((out_dim, in_dim // group_size), dtype=mx.uint8)
    bias = mx.ones((out_dim,), dtype=mx.bfloat16)

    qw = QuantizedWeight(
        weight=w,
        scales=s,
        biases=None,
        group_size=group_size,
        bits=bits,
        mode="mxfp4",
        additive_bias=bias,
    )

    x = mx.random.normal((1, in_dim)).astype(mx.bfloat16)
    out = quantized_linear(x, qw)
    assert out.shape == (1, out_dim)
