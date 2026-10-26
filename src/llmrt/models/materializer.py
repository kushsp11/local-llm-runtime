"""Tensor materialization boundary converting raw storage/host bytes into shaped, typed MLX arrays.

Validates:
- Byte counts match shape and dtype itemsize
- Proper dtype mapping (F32, F16, BF16)
- Preserves shape and strides
"""
from __future__ import annotations

import logging
from typing import Any

from llmrt.models.manifest import TensorMetadata
from llmrt.models.safetensors_parser import DTYPE_ITEMSIZE

logger = logging.getLogger(__name__)


class TensorMaterializationError(ValueError):
    """Raised when tensor bytes or metadata fail validation during materialization."""
    pass


class TensorMaterializer:
    """Safely materializes device-backed tensor representations from metadata and raw bytes."""

    @staticmethod
    def validate_byte_length(meta: TensorMetadata, raw_bytes: bytes) -> None:
        """Verify that actual byte length matches expected byte length from shape and dtype."""
        itemsize = DTYPE_ITEMSIZE.get(meta.dtype.upper())
        if itemsize is None:
            raise TensorMaterializationError(
                f"Unsupported dtype '{meta.dtype}' for tensor '{meta.name}'"
            )

        num_elements = 1
        for dim in meta.shape:
            num_elements *= dim

        expected_bytes = num_elements * itemsize
        actual_bytes = len(raw_bytes)

        if expected_bytes != actual_bytes:
            raise TensorMaterializationError(
                f"Byte length mismatch for tensor '{meta.name}': expected {expected_bytes} bytes "
                f"({meta.shape} of {meta.dtype}), got {actual_bytes} bytes"
            )

    @classmethod
    def to_mlx_array(cls, meta: TensorMetadata, raw_bytes: bytes) -> Any:
        """Convert raw bytes and TensorMetadata into a shaped, typed MLX array.

        Validates byte count and returns an mlx.core.array living in Apple unified memory.
        """
        import mlx.core as mx

        cls.validate_byte_length(meta, raw_bytes)

        dtype_map = {
            "F32": mx.float32,
            "FLOAT32": mx.float32,
            "F16": mx.float16,
            "FLOAT16": mx.float16,
            "BF16": mx.bfloat16,
            "BFLOAT16": mx.bfloat16,
            "I64": mx.int64,
            "INT64": mx.int64,
            "I32": mx.int32,
            "INT32": mx.int32,
            "I16": mx.int16,
            "INT16": mx.int16,
            "I8": mx.int8,
            "INT8": mx.int8,
            "U8": mx.uint8,
            "UINT8": mx.uint8,
            "U16": mx.uint16,
            "UINT16": mx.uint16,
            "U32": mx.uint32,
            "UINT32": mx.uint32,
            "U64": mx.uint64,
            "UINT64": mx.uint64,
            "BOOL": mx.bool_,
        }

        mx_dtype = dtype_map.get(meta.dtype.upper())
        if mx_dtype is None:
            raise TensorMaterializationError(
                f"Unsupported MLX dtype mapping for '{meta.dtype}' on tensor '{meta.name}'"
            )

        try:
            # Create MLX array from raw bytes memoryview
            arr = mx.array(memoryview(raw_bytes))
            # Cast/view to target dtype
            arr = arr.view(mx_dtype)
            # Reshape to expected tensor shape
            arr = arr.reshape(meta.shape)
            mx.eval(arr)
            if hasattr(mx, "synchronize"):
                mx.synchronize()
            return arr
        except Exception as e:
            logger.error("Failed to materialize MLX array for '%s': %s", meta.name, e)
            raise TensorMaterializationError(
                f"Failed to materialize MLX array for '{meta.name}': {e}"
            ) from e
