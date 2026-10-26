from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Protocol, runtime_checkable


class DeviceMemoryError(RuntimeError):
    """Raised when device memory operations fail (e.g. out of memory, no eviction candidate)."""
    pass


@dataclass
class DeviceBuffer:
    """Represents a resident buffer allocated in the device memory tier.

    Retains:
    - tensor_name: Name of the tensor stored in device memory
    - size_bytes: Number of bytes occupied
    - data: Stored payload bytes or device handle
    - is_resident: Whether data is currently resident on device
    - last_used_step: Logical step timestamp for LRU tracking
    - is_in_flight: Whether this buffer is currently undergoing asynchronous transfer
    - is_pinned: Whether this buffer is pinned (cannot be evicted while executing)
    - device_handle: Framework-specific device-backed array or handle (e.g. mlx.core.array)
    """
    tensor_name: str
    size_bytes: int
    data: Any
    is_resident: bool = True
    last_used_step: float = 0.0
    is_in_flight: bool = False
    is_pinned: bool = False
    device_handle: Any = None
    is_quantized: bool = False
    quant_weight: Any = None

    def touch(self, step: float | None = None) -> None:
        self.last_used_step = step if step is not None else time.monotonic()


@runtime_checkable
class DeviceBackend(Protocol):
    """Abstract interface for accelerator / device memory backends."""

    def transfer_to_device(self, tensor_name: str, host_data: bytes) -> DeviceBuffer:
        """Transfer host data into device buffer."""
        ...

    def transfer_to_host(self, buffer: DeviceBuffer) -> bytes:
        """Transfer device buffer back to host data."""
        ...

    def execute_operation(
        self,
        op_name: str,
        inputs: list[DeviceBuffer],
        **kwargs: Any,
    ) -> DeviceBuffer:
        """Execute a tensor operation on the device backend."""
        ...


class SimulatedDeviceBackend:
    """Simulated device backend modeling host <-> device transfers with configurable latency."""

    def __init__(
        self,
        transfer_latency_ms: float = 0.0,
        fail_transfers_for: set[str] | None = None,
    ) -> None:
        self.transfer_latency_ms = transfer_latency_ms
        self.fail_transfers_for = fail_transfers_for or set()
        self.transfer_count = 0
        self.total_bytes_transferred = 0
        self.operation_count = 0

    def transfer_to_device(self, tensor_name: str, host_data: bytes) -> DeviceBuffer:
        if tensor_name in self.fail_transfers_for:
            raise DeviceMemoryError(f"Simulated transfer failure for tensor '{tensor_name}'")

        if self.transfer_latency_ms > 0:
            time.sleep(self.transfer_latency_ms / 1000.0)

        self.transfer_count += 1
        self.total_bytes_transferred += len(host_data)

        return DeviceBuffer(
            tensor_name=tensor_name,
            size_bytes=len(host_data),
            data=host_data,
            is_resident=True,
            last_used_step=time.monotonic(),
        )

    def transfer_to_host(self, buffer: DeviceBuffer) -> bytes:
        if self.transfer_latency_ms > 0:
            time.sleep(self.transfer_latency_ms / 1000.0)
        return buffer.data

    def execute_operation(
        self,
        op_name: str,
        inputs: list[DeviceBuffer],
        **kwargs: Any,
    ) -> DeviceBuffer:
        self.operation_count += 1
        out_name = kwargs.get("output_name", f"sim_out_{op_name}")
        out_size = inputs[0].size_bytes if inputs else 0
        return DeviceBuffer(
            tensor_name=out_name,
            size_bytes=out_size,
            data=b"\x00" * out_size,
            is_resident=True,
            last_used_step=time.monotonic(),
        )

