from dataclasses import dataclass
from pathlib import Path
import os
import threading

from .manifest import TensorRecord


@dataclass(frozen=True)
class TensorLocation:
    path: Path
    offset: int
    nbytes: int


class TensorStore:
    """Random-access tensor storage backed by a local file.

    v0 deliberately uses pread-style reads and does not load the whole model.
    """

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self._fd = os.open(self.model_path, os.O_RDONLY)
        self._lock = threading.Lock()

    def read(self, record: TensorRecord) -> bytes:
        with self._lock:
            data = os.pread(self._fd, record.nbytes, record.offset)
        if len(data) != record.nbytes:
            raise IOError(
                f"Short read for {record.name}: expected {record.nbytes}, got {len(data)}"
            )
        return data

    def close(self) -> None:
        os.close(self._fd)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
