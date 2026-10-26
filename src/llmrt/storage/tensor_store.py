from dataclasses import dataclass
from pathlib import Path
import os
import threading
from typing import Any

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

    def __init__(
        self,
        model_path: Path,
        io_delay_ms: float = 0.0,
        direct_io: bool = False,
    ):
        self.model_path = Path(model_path)
        self.io_delay_ms = io_delay_ms
        self.direct_io = direct_io
        self._fds: dict[Path, int] = {}
        self._lock = threading.Lock()

        # If model_path is a file, eagerly open it; if directory, descriptors are opened on demand
        if self.model_path.is_file():
            self._fds[self.model_path.resolve()] = self._open_fd(self.model_path)

    def _open_fd(self, path: Path) -> int:
        fd = os.open(path, os.O_RDONLY)
        if self.direct_io:
            try:
                import fcntl
                if hasattr(fcntl, "F_NOCACHE"):
                    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            except Exception:
                pass
        return fd

    def _get_fd(self, path: Path) -> int:
        resolved = path.resolve()
        if resolved not in self._fds:
            self._fds[resolved] = self._open_fd(resolved)
        return self._fds[resolved]

    def read(self, record: Any) -> bytes:
        if self.io_delay_ms > 0:
            import time
            time.sleep(self.io_delay_ms / 1000.0)

        offset = getattr(record, "offset", None)
        nbytes = getattr(record, "nbytes", None)
        name = getattr(record, "name", "unknown")
        target_path = self.model_path

        if offset is None or nbytes is None:
            # Check if record has location object (e.g. TensorMetadata)
            loc = getattr(record, "location", None)
            if loc is not None:
                offset = loc.offset
                nbytes = loc.length
                if getattr(loc, "file_path", None) is not None:
                    target_path = Path(loc.file_path)

        if offset is None or nbytes is None:
            raise TypeError(f"Invalid record type {type(record).__name__}; missing offset/nbytes")

        with self._lock:
            fd = self._get_fd(target_path)
            data = os.pread(fd, nbytes, offset)
        if len(data) != nbytes:
            raise IOError(
                f"Short read for {name}: expected {nbytes}, got {len(data)}"
            )
        return data

    def close(self) -> None:
        with self._lock:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except Exception:
                    pass
            self._fds.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
