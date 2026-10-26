"""M17 — Layer Working Set and Explicit Prefetch State Representation.

Tracks tensor residency classes (STATIC vs STREAMABLE) and explicit layer
working sets with logical and resident byte accounting, prefetch state transitions,
and timestamps for pipeline overlap verification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
import time
from typing import Any

from llmrt.device.buffer import DeviceBuffer

logger = logging.getLogger(__name__)


class TensorResidencyClass(str, Enum):
    STATIC = "static"          # embed_tokens, final norm, tied LM-head
    STREAMABLE = "streamable"  # per-layer transformer weights


class PrefetchState(str, Enum):
    NOT_REQUESTED = "NOT_REQUESTED"
    REQUESTED = "REQUESTED"
    LOADING = "LOADING"
    STAGED = "STAGED"
    RESIDENT = "RESIDENT"
    CONSUMING = "CONSUMING"
    RELEASE_PENDING = "RELEASE_PENDING"
    EVICTED = "EVICTED"
    DEFERRED = "DEFERRED"


@dataclass
class LayerWorkingSetTimestamps:
    request_time: float | None = None
    load_start: float | None = None
    load_complete: float | None = None
    staged_time: float | None = None
    compute_start: float | None = None
    compute_end: float | None = None
    release_time: float | None = None
    eviction_time: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        return {
            "request_time": self.request_time,
            "load_start": self.load_start,
            "load_complete": self.load_complete,
            "staged_time": self.staged_time,
            "compute_start": self.compute_start,
            "compute_end": self.compute_end,
            "release_time": self.release_time,
            "eviction_time": self.eviction_time,
        }


@dataclass
class LayerWorkingSet:
    """Explicit representation of all weights and state required for a single transformer layer.

    Contains:
    - layer_id
    - input_layernorm
    - qkv (or q_proj, k_proj, v_proj)
    - o_proj
    - post_attention_layernorm
    - gate_proj
    - up_proj
    - down_proj
    """
    layer_id: int
    tensor_names: dict[str, str] = field(default_factory=dict)
    logical_bytes: int = 0
    resident_bytes: int = 0
    inflight_bytes: int = 0
    prefetch_state: PrefetchState = PrefetchState.NOT_REQUESTED
    last_use: float = 0.0
    staging_slot: str | None = None  # "STAGING_A", "STAGING_B", or None
    buffers: dict[str, DeviceBuffer] = field(default_factory=dict)
    timestamps: LayerWorkingSetTimestamps = field(default_factory=LayerWorkingSetTimestamps)

    # State transition history for debugging / verification
    transition_history: list[tuple[PrefetchState, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.tensor_names:
            # Standard names for transformer layer
            pfx = f"model.layers.{self.layer_id}"
            self.tensor_names = {
                "input_layernorm": f"{pfx}.input_layernorm.weight",
                "qkv": f"{pfx}.self_attn.qkv_proj.weight",
                "o_proj": f"{pfx}.self_attn.o_proj.weight",
                "post_attention_layernorm": f"{pfx}.post_attention_layernorm.weight",
                "gate_proj": f"{pfx}.mlp.gate_proj.weight",
                "up_proj": f"{pfx}.mlp.up_proj.weight",
                "down_proj": f"{pfx}.mlp.down_proj.weight",
            }
        self.transition_history.append((self.prefetch_state, time.perf_counter()))

    def transition_to(self, new_state: PrefetchState) -> None:
        """Explicit prefetch state transition with timestamp recording."""
        now = time.perf_counter()
        self.prefetch_state = new_state
        self.transition_history.append((new_state, now))

        if new_state == PrefetchState.REQUESTED:
            if self.timestamps.request_time is None:
                self.timestamps.request_time = now
        elif new_state == PrefetchState.LOADING:
            if self.timestamps.load_start is None:
                self.timestamps.load_start = now
        elif new_state == PrefetchState.STAGED:
            if self.timestamps.load_complete is None:
                self.timestamps.load_complete = now
            self.timestamps.staged_time = now
        elif new_state == PrefetchState.CONSUMING:
            if self.timestamps.compute_start is None:
                self.timestamps.compute_start = now
        elif new_state == PrefetchState.RELEASE_PENDING:
            if self.timestamps.compute_end is None:
                self.timestamps.compute_end = now
            self.timestamps.release_time = now
        elif new_state == PrefetchState.EVICTED:
            self.timestamps.eviction_time = now
            self.resident_bytes = 0
            self.buffers.clear()
        elif new_state == PrefetchState.DEFERRED:
            self.inflight_bytes = 0

    @property
    def is_ready(self) -> bool:
        return self.prefetch_state in (PrefetchState.STAGED, PrefetchState.RESIDENT, PrefetchState.CONSUMING)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "logical_bytes": self.logical_bytes,
            "resident_bytes": self.resident_bytes,
            "inflight_bytes": self.inflight_bytes,
            "prefetch_state": self.prefetch_state.value,
            "staging_slot": self.staging_slot,
            "last_use": self.last_use,
            "timestamps": self.timestamps.to_dict(),
        }
