"""M14 — Packed Tensor Metadata and Packing Registry.

Provides explicit, reproducible metadata describing packed weight tensors synthesized
from multiple underlying model tensors (such as Q, K, and V projection weights).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from llmrt.models.manifest import TensorLocation, TensorMetadata


@dataclass(frozen=True)
class PackedSlice:
    """Logical mapping of a source tensor slice into a packed destination tensor."""
    source_name: str
    source_shape: tuple[int, ...]
    source_offset_bytes: int
    source_length_bytes: int
    dest_start_row: int
    dest_end_row: int


@dataclass(frozen=True)
class PackedTensorMetadata:
    """Rich metadata describing a packed weight tensor.
    
    Guarantees:
    - Original Safetensors files remain unchanged.
    - Explicit mapping to source tensors and offsets.
    - Deterministic fingerprint for validation and invalidation.
    - Explicit byte size and dtype preservation.
    """
    name: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int
    source_tensor_names: tuple[str, ...]
    slices: tuple[PackedSlice, ...]
    packing_format: str = "concat_dim0"
    version: str = "1.0"
    fingerprint: str = ""

    @classmethod
    def create_qkv_metadata(
        cls,
        name: str,
        q_meta: TensorMetadata,
        k_meta: TensorMetadata,
        v_meta: TensorMetadata,
    ) -> PackedTensorMetadata:
        """Construct deterministic packed metadata for QKV weights."""
        if q_meta.dtype != k_meta.dtype or q_meta.dtype != v_meta.dtype:
            raise ValueError(
                f"Cannot pack QKV with mismatched dtypes: "
                f"Q={q_meta.dtype}, K={k_meta.dtype}, V={v_meta.dtype}"
            )
        if len(q_meta.shape) != 2 or len(k_meta.shape) != 2 or len(v_meta.shape) != 2:
            raise ValueError("All QKV projection weights must be 2D matrices")
        if q_meta.shape[1] != k_meta.shape[1] or q_meta.shape[1] != v_meta.shape[1]:
            raise ValueError(
                f"Mismatched input dimensions: Q in={q_meta.shape[1]}, "
                f"K in={k_meta.shape[1]}, V in={v_meta.shape[1]}"
            )

        q_rows, in_dim = q_meta.shape
        k_rows, _ = k_meta.shape
        v_rows, _ = v_meta.shape
        packed_rows = q_rows + k_rows + v_rows
        packed_shape = (packed_rows, in_dim)
        total_bytes = q_meta.nbytes + k_meta.nbytes + v_meta.nbytes

        slices = (
            PackedSlice(
                source_name=q_meta.name,
                source_shape=q_meta.shape,
                source_offset_bytes=q_meta.location.offset,
                source_length_bytes=q_meta.nbytes,
                dest_start_row=0,
                dest_end_row=q_rows,
            ),
            PackedSlice(
                source_name=k_meta.name,
                source_shape=k_meta.shape,
                source_offset_bytes=k_meta.location.offset,
                source_length_bytes=k_meta.nbytes,
                dest_start_row=q_rows,
                dest_end_row=q_rows + k_rows,
            ),
            PackedSlice(
                source_name=v_meta.name,
                source_shape=v_meta.shape,
                source_offset_bytes=v_meta.location.offset,
                source_length_bytes=v_meta.nbytes,
                dest_start_row=q_rows + k_rows,
                dest_end_row=packed_rows,
            ),
        )

        # Compute deterministic cryptographic fingerprint
        fp_payload = {
            "name": name,
            "packed_shape": packed_shape,
            "dtype": q_meta.dtype,
            "sources": [q_meta.name, k_meta.name, v_meta.name],
            "source_offsets": [s.source_offset_bytes for s in slices],
            "source_lengths": [s.source_length_bytes for s in slices],
        }
        fp_str = json.dumps(fp_payload, sort_keys=True)
        fingerprint = hashlib.sha256(fp_str.encode("utf-8")).hexdigest()

        return cls(
            name=name,
            shape=packed_shape,
            dtype=q_meta.dtype,
            nbytes=total_bytes,
            source_tensor_names=(q_meta.name, k_meta.name, v_meta.name),
            slices=slices,
            fingerprint=fingerprint,
        )

    def to_tensor_metadata(self) -> TensorMetadata:
        """Expose as standard TensorMetadata with virtual location."""
        return TensorMetadata(
            name=self.name,
            shape=self.shape,
            dtype=self.dtype,
            nbytes=self.nbytes,
            location=TensorLocation(file_path=Path("packed://memory"), offset=0, length=self.nbytes),
            component="qkv_proj",
            role="packed_qkv_projection",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "nbytes": self.nbytes,
            "source_tensor_names": list(self.source_tensor_names),
            "packing_format": self.packing_format,
            "version": self.version,
            "fingerprint": self.fingerprint,
            "slices": [
                {
                    "source_name": s.source_name,
                    "source_shape": list(s.source_shape),
                    "source_offset_bytes": s.source_offset_bytes,
                    "source_length_bytes": s.source_length_bytes,
                    "dest_start_row": s.dest_start_row,
                    "dest_end_row": s.dest_end_row,
                }
                for s in self.slices
            ],
        }


class PackedWeightRegistry:
    """Registry managing packed tensor metadata and on-demand synthesis."""

    def __init__(self) -> None:
        self._packed_metadata: dict[str, PackedTensorMetadata] = {}

    def register(self, meta: PackedTensorMetadata) -> None:
        self._packed_metadata[meta.name] = meta

    def get(self, name: str) -> PackedTensorMetadata | None:
        return self._packed_metadata.get(name)

    def has(self, name: str) -> bool:
        return name in self._packed_metadata

    def clear(self) -> None:
        self._packed_metadata.clear()

    @property
    def registered_names(self) -> list[str]:
        return list(self._packed_metadata.keys())

    def auto_register_qkv_layers(self, manifest: Any, num_layers: int | None = None) -> list[PackedTensorMetadata]:
        """Automatically detect Q, K, V weights across all layers in the manifest and register packed QKV metadata."""
        registered = []
        # Find how many layers exist if not specified
        if num_layers is None:
            max_l = -1
            tensors = getattr(manifest, "tensors", [])
            for t in tensors:
                name = getattr(t, "name", "")
                if ".self_attn.q_proj.weight" in name and "layers." in name:
                    parts = name.split(".")
                    try:
                        l_idx = parts.index("layers")
                        idx = int(parts[l_idx + 1])
                        if idx > max_l:
                            max_l = idx
                    except (ValueError, IndexError):
                        pass
            num_layers = max_l + 1

        for L in range(num_layers):
            for pfx in ("model.layers.", "language_model.model.layers."):
                q_name = f"{pfx}{L}.self_attn.q_proj.weight"
                k_name = f"{pfx}{L}.self_attn.k_proj.weight"
                v_name = f"{pfx}{L}.self_attn.v_proj.weight"
                packed_name = f"{pfx}{L}.self_attn.qkv_proj.weight"

                q_meta = manifest.get_tensor(q_name) if hasattr(manifest, "get_tensor") else None
                k_meta = manifest.get_tensor(k_name) if hasattr(manifest, "get_tensor") else None
                v_meta = manifest.get_tensor(v_name) if hasattr(manifest, "get_tensor") else None

                if q_meta is not None and k_meta is not None and v_meta is not None:
                    if q_meta.dtype.upper() in ("U32", "UINT32", "U8", "UINT8"):
                        # Pre-quantized weights have separate scales and biases and must not be packed
                        continue
                    p_meta = PackedTensorMetadata.create_qkv_metadata(
                        name=packed_name,
                        q_meta=q_meta,
                        k_meta=k_meta,
                        v_meta=v_meta,
                    )
                    self.register(p_meta)
                    registered.append(p_meta)
        return registered

    def synthesize_bytes(self, packed_name: str, host_reader: Any) -> bytes:
        """Synthesize raw bytes for packed tensor using host_reader(tensor_name_or_meta) -> bytes."""
        meta = self.get(packed_name)
        if meta is None:
            raise KeyError(f"No packed tensor metadata registered for '{packed_name}'")

        chunks = []
        for s in meta.slices:
            src_bytes = host_reader(s.source_name)
            if len(src_bytes) != s.source_length_bytes:
                raise ValueError(
                    f"Slice length mismatch for {s.source_name}: "
                    f"expected {s.source_length_bytes} bytes, got {len(src_bytes)}"
                )
            chunks.append(src_bytes)
        combined = b"".join(chunks)
        if len(combined) != meta.nbytes:
            raise ValueError(
                f"Synthesized packed tensor {packed_name} has invalid byte length: "
                f"expected {meta.nbytes}, got {len(combined)}"
            )
        return combined
