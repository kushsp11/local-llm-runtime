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


def quantized_linear(x: Any, qw: QuantizedWeight) -> Any:
    """Perform direct hardware-accelerated linear projection Y = X @ W.T without dequantization.

    Uses Apple Silicon SIMD / tensor cores via MLX mx.quantized_matmul.
    """
    import mlx.core as mx

    out = mx.quantized_matmul(
        x,
        qw.weight,
        scales=qw.scales,
        biases=qw.biases,
        transpose=True,
        group_size=qw.group_size,
        bits=qw.bits,
    )
    mx.eval(out)
    return out
