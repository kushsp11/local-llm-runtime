from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TensorLocation:
    """Physical storage location of a tensor."""
    file_path: Path
    offset: int
    length: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": str(self.file_path),
            "offset": self.offset,
            "length": self.length,
        }


@dataclass(frozen=True)
class TensorMetadata:
    """Rich metadata for a model tensor, combining physical storage and semantic model role."""
    name: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int
    location: TensorLocation
    layer: int | None = None
    component: str | None = None  # e.g., 'q_proj', 'k_proj', 'mlp_up', 'embed_tokens'
    role: str | None = None       # e.g., 'q_projection', 'attention_output', 'embedding'

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "nbytes": self.nbytes,
            "location": self.location.to_dict(),
            "layer": self.layer,
            "component": self.component,
            "role": self.role,
        }


from llmrt.models.config import ModelConfig


@dataclass
class ModelManifest:
    """Comprehensive model manifest describing identity, architecture, and tensor inventory."""
    model_name: str
    architecture: str
    tensors: list[TensorMetadata]
    config: ModelConfig | None = None
    source_files: list[Path] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._tensor_index: dict[str, TensorMetadata] = {t.name: t for t in self.tensors}

    def get_tensor(self, name: str) -> TensorMetadata | None:
        return self._tensor_index.get(name)

    @property
    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    @property
    def tensor_count(self) -> int:
        return len(self.tensors)
