"""Quantized Weight Representation and Group-wise Affine Quantization Primitives (Milestone M19).

Provides:
- QuantizedWeight data structure encapsulating packed weights, per-group scales, and biases
- Hardware-accelerated group-wise affine quantization via Apple Silicon / MLX primitives
- On-the-fly and ahead-of-time layer weight quantization
- Static memory estimation for quantized layer working sets
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence


@dataclass
class QuantizedWeight:
    """Represents a weight tensor in packed group-wise quantized format.

    Attributes:
    - weight: Packed integer mx.array (uint32)
    - scales: Per-group scale factor mx.array (float16)
    - biases: Per-group zero-point bias mx.array (float16)
    - group_size: Quantization group block size (e.g. 32, 64, 128)
    - bits: Bit precision per parameter (4 or 8)
    - shape: Original unquantized tensor shape (out_features, in_features)
    - nbytes: Total physical memory consumption (weight + scales + biases)
    - original_dtype: Original floating point dtype string (e.g. "F16", "BF16", "F32")
    """
    weight: Any
    scales: Any
    biases: Any
    group_size: int = 64
    bits: int = 4
    shape: tuple[int, ...] = ()
    nbytes: int = 0
    original_dtype: str = "F16"
    mode: str = "affine"
    additive_bias: Any = None

    @property
    def compression_ratio(self) -> float:
        """Ratio of unquantized FP16 memory footprint to quantized physical footprint."""
        if not self.shape or self.nbytes == 0:
            return 1.0
        num_elements = math.prod(self.shape)
        fp16_bytes = num_elements * 2
        return fp16_bytes / self.nbytes


def estimate_quantized_nbytes(
    shape: Sequence[int],
    group_size: int = 64,
    bits: int = 4,
) -> int:
    """Compute exact physical memory footprint in bytes for a quantized weight matrix.

    Memory = packed_weight_bytes + scales_bytes (FP16) + biases_bytes (FP16).
    """
    num_elements = math.prod(shape)
    # Packed integers: bits per element (4 bits = 0.5 bytes, 8 bits = 1 byte)
    packed_bytes = int(math.ceil(num_elements * (bits / 8.0)))
    # Number of groups
    num_groups = int(math.ceil(num_elements / float(group_size)))
    # Scales (FP16 = 2 bytes) and Biases (FP16 = 2 bytes)
    scale_bias_bytes = num_groups * 4
    return packed_bytes + scale_bias_bytes


def quantize_array(
    arr: Any,
    group_size: int = 64,
    bits: int = 4,
) -> QuantizedWeight:
    """Quantize an MLX floating-point weight matrix into a QuantizedWeight structure.

    Parameters:
    - arr: mlx.core.array of shape (out_features, in_features)
    - group_size: Elements per quantization group (default 64)
    - bits: Target bit-width (4 or 8)

    Returns:
    - QuantizedWeight ready for hardware-accelerated mx.quantized_matmul
    """
    import mlx.core as mx

    if not isinstance(arr, mx.array):
        arr = mx.array(arr)

    orig_shape = tuple(arr.shape)
    orig_dtype = str(arr.dtype).replace("mlx.core.", "").upper()

    qw, scales, biases = mx.quantize(arr, group_size=group_size, bits=bits)
    mx.eval(qw, scales, biases)

    total_nbytes = qw.nbytes + scales.nbytes + biases.nbytes

    return QuantizedWeight(
        weight=qw,
        scales=scales,
        biases=biases,
        group_size=group_size,
        bits=bits,
        shape=orig_shape,
        nbytes=total_nbytes,
        original_dtype=orig_dtype,
    )


def dequantize_weight(qw: QuantizedWeight) -> Any:
    """Reconstruct full-precision tensor from a QuantizedWeight for mathematical verification."""
    import mlx.core as mx

    reconstructed = mx.dequantize(
        qw.weight,
        qw.scales,
        qw.biases,
        group_size=qw.group_size,
        bits=qw.bits,
    )
    mx.eval(reconstructed)
    return reconstructed


def resolve_quantization_meta(
    tensor_name: str,
    meta_shape: Sequence[int],
    meta_dtype: str,
    scales_shape: Sequence[int] | None = None,
    manifest_config: Any = None,
) -> tuple[int, int, str]:
    """Resolve (group_size, bits, mode) for a quantized weight tensor.

    Uses manifest config quantization settings if available, otherwise infers
    from tensor dimensions.
    """
    quant_cfg: dict[str, Any] = {}
    if manifest_config is not None:
        extra = getattr(manifest_config, "extra", {}) or {}
        quant_cfg = (
            getattr(manifest_config, "quantization", None)
            or extra.get("quantization")
            or extra.get("quantization_config")
            or {}
        )
        if not isinstance(quant_cfg, dict):
            quant_cfg = {}

    module_name = tensor_name[:-7] if tensor_name.endswith(".weight") else tensor_name
    t_cfg = quant_cfg.get(module_name, {})
    if not isinstance(t_cfg, dict):
        t_cfg = {}

    group_size = t_cfg.get("group_size") or quant_cfg.get("group_size")
    bits = t_cfg.get("bits") or quant_cfg.get("bits")
    mode = t_cfg.get("mode") or quant_cfg.get("mode") or "affine"

    if group_size is not None and bits is not None:
        return int(group_size), int(bits), str(mode)

    # If group_size is known but bits is not
    if group_size is not None and scales_shape:
        in_feat = scales_shape[-1] * int(group_size)
        packed_bytes = meta_shape[-1] * (4 if "32" in meta_dtype.upper() else 1)
        bits = int(round((packed_bytes * 8) / in_feat)) if in_feat > 0 else 4
        return int(group_size), int(bits), str(mode)

    # If bits is known but group_size is not
    if bits is not None and scales_shape:
        in_feat = meta_shape[-1] * (32 // int(bits))
        group_size = in_feat // scales_shape[-1] if scales_shape[-1] > 0 else 64
        return int(group_size), int(bits), str(mode)

    # Fallback default
    group_size = 64
    if scales_shape:
        in_feat = scales_shape[-1] * int(group_size)
        packed_bytes = meta_shape[-1] * (4 if "32" in meta_dtype.upper() else 1)
        bits = int(round((packed_bytes * 8) / in_feat)) if in_feat > 0 else 4
    else:
        bits = 4

    return int(group_size), int(bits), str(mode)


def quantized_linear(x: Any, qw: QuantizedWeight) -> Any:
    """Perform direct hardware-accelerated linear projection Y = X @ W.T without dequantization.

    Uses Apple Silicon SIMD / tensor cores via MLX mx.quantized_matmul.
    """
    import mlx.core as mx

    kwargs: dict[str, Any] = {
        "group_size": qw.group_size,
        "bits": qw.bits,
    }
    mode = getattr(qw, "mode", "affine")
    if mode:
        kwargs["mode"] = mode

    biases = qw.biases
    if mode == "mxfp4":
        biases = None

    out = mx.quantized_matmul(
        x,
        qw.weight,
        scales=qw.scales,
        biases=biases,
        transpose=True,
        **kwargs,
    )
    add_bias = getattr(qw, "additive_bias", None)
    if add_bias is not None:
        out = out + add_bias
    mx.eval(out)
    return out
