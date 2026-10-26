"""M15 — Explicit Tensor Lifecycle and Residency Tracking.

Represents explicit runtime-visible lifecycle states for model tensors in unified memory:
    STORAGE
       ↓
    HOST
       ↓
    PREFETCH_PENDING
       ↓
    DEVICE_RESIDENT
       ↓
    IN_USE
       ↓
    EVICT_PENDING
       ↓
    HOST

Provides accurate systems terminology for Apple Silicon unified memory:
- Logical residency (managed by DeviceMemoryManager)
- Runtime-managed device cache
- Tensor materialization state
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import time
from typing import Any


class TensorLifecycleState(str, Enum):
    STORAGE = "storage"
    HOST = "host"
    PREFETCH_PENDING = "prefetch_pending"
    DEVICE_RESIDENT = "device_resident"
    IN_USE = "in_use"
    EVICT_PENDING = "evict_pending"


@dataclass
class TensorLifecycleRecord:
    tensor_name: str
    state: TensorLifecycleState
    nbytes: int
    last_state_change: float = 0.0
    materialized: bool = False
    is_pinned: bool = False
    access_count: int = 0

    def transition_to(self, new_state: TensorLifecycleState) -> None:
        self.state = new_state
        self.last_state_change = time.monotonic()
        if new_state == TensorLifecycleState.IN_USE:
            self.access_count += 1
            self.materialized = True
        elif new_state == TensorLifecycleState.DEVICE_RESIDENT:
            self.materialized = True
        elif new_state in (TensorLifecycleState.STORAGE, TensorLifecycleState.HOST):
            self.materialized = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor_name": self.tensor_name,
            "state": self.state.value,
            "nbytes": self.nbytes,
            "last_state_change": self.last_state_change,
            "materialized": self.materialized,
            "is_pinned": self.is_pinned,
            "access_count": self.access_count,
        }


class TensorLifecycleTracker:
    """Tracks logical lifecycle state across all model tensors."""

    def __init__(self) -> None:
        self._records: dict[str, TensorLifecycleRecord] = {}

    def register_tensor(self, name: str, nbytes: int, initial_state: TensorLifecycleState = TensorLifecycleState.STORAGE) -> TensorLifecycleRecord:
        rec = TensorLifecycleRecord(
            tensor_name=name,
            state=initial_state,
            nbytes=nbytes,
            last_state_change=time.monotonic(),
        )
        self._records[name] = rec
        return rec

    def get(self, name: str) -> TensorLifecycleRecord | None:
        return self._records.get(name)

    def transition(self, name: str, new_state: TensorLifecycleState) -> None:
        rec = self._records.get(name)
        if rec is not None:
            rec.transition_to(new_state)

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        bytes_by_state: dict[str, int] = {}
        for r in self._records.values():
            s = r.state.value
            counts[s] = counts.get(s, 0) + 1
            bytes_by_state[s] = bytes_by_state.get(s, 0) + r.nbytes
        return {
            "total_tensors": len(self._records),
            "state_counts": counts,
            "bytes_by_state": bytes_by_state,
        }
