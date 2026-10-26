from dataclasses import dataclass, asdict
from pathlib import Path
import json


@dataclass(frozen=True)
class TensorRecord:
    name: str
    offset: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]
    layer: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ModelManifest:
    name: str
    source: str
    tensors: list[TensorRecord]
    data_offset: int = 0

    def save(self, path: Path) -> None:
        payload = {
            "name": self.name,
            "source": self.source,
            "data_offset": self.data_offset,
            "tensors": [t.to_dict() for t in self.tensors],
        }
        path.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: Path) -> "ModelManifest":
        payload = json.loads(path.read_text())
        tensors = [TensorRecord(**t) for t in payload["tensors"]]
        return cls(
            name=payload["name"],
            source=payload["source"],
            data_offset=payload.get("data_offset", 0),
            tensors=tensors,
        )
