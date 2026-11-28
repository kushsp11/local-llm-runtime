"""Server configuration and options for llmrt serve."""
from __future__ import annotations

import dataclasses


@dataclasses.dataclass
class ServerConfig:
    """Configuration options for llmrt serve."""

    host: str = "127.0.0.1"
    port: int = 8000
    model_path: str = "models/SmolLM2-135M"
    device_capacity_bytes: int = 1024 * 1024 * 1024  # 1.0 GB
    kv_budget_bytes: int | None = 256 * 1024 * 1024  # 256 MB
    execution_mode: str = "segmented"
    quantize_weights: bool = False
    quant_bits: int = 4
    quant_group_size: int = 64
    quantize_kv: bool = False
    kv_quant_bits: int = 8
    kv_quant_group_size: int = 32
    speculative: bool = False
    speculative_k: int = 4
    api_key: str | None = None
    allow_unauthenticated: bool = False
    cors_allowed_origins: list[str] | None = None
    enable_attention_sink: bool = True
    sink_tokens: int = 4
    sliding_window_size: int | None = 2048
    repetition_penalty: float = 1.15
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    lazy_load: bool = False


__all__ = ["ServerConfig"]
