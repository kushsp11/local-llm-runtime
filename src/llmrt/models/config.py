"""Model configuration abstraction for local-llm-runtime.

Parses, validates, and standardizes model hyperparameters from Hugging Face
config.json and internal model manifests.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    """Standardized configuration capturing transformer hyper-parameters."""

    architecture: str = "LlamaForCausalLM"
    model_type: str = "llama"
    architectures: list[str] = field(default_factory=lambda: ["LlamaForCausalLM"])
    num_hidden_layers: int = 32
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: int = 128
    vocab_size: int = 32000
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rope_scaling: dict[str, Any] | None = None
    rope_traditional: bool = False
    rms_norm_eps: float = 1e-5
    bos_token_id: int = 1
    eos_token_id: int = 2
    eos_token_ids: list[int] = field(default_factory=list)
    no_rope_layer_indices: list[int] = field(default_factory=list)
    num_local_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    tie_word_embeddings: bool = False
    torch_dtype: str = "float32"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_moe(self) -> bool:
        return self.num_local_experts > 1 or self.num_experts_per_tok > 0

    def __getattr__(self, name: str) -> Any:
        extra = self.__dict__.get("extra")
        if extra and name in extra:
            return extra[name]
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def __post_init__(self) -> None:
        if self.head_dim is None or self.head_dim <= 0:
            if self.num_attention_heads > 0:
                self.head_dim = self.hidden_size // self.num_attention_heads
            else:
                self.head_dim = 64
        if self.num_key_value_heads is None or self.num_key_value_heads <= 0:
            self.num_key_value_heads = self.num_attention_heads

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        """Construct ModelConfig from dictionary (e.g. parsed config.json)."""
        d = dict(data)
        archs = d.get("architectures", [])
        arch = archs[0] if archs else d.get("model_type", "llama")

        hidden_size = int(d.get("hidden_size", 4096))
        num_attention_heads = int(d.get("num_attention_heads", 32))
        num_key_value_heads = int(d.get("num_key_value_heads", num_attention_heads))
        head_dim = int(d.get("head_dim", hidden_size // max(1, num_attention_heads)))
        intermediate_size = int(d.get("intermediate_size", 4 * hidden_size))
        num_hidden_layers = int(d.get("num_hidden_layers", 32))
        vocab_size = int(d.get("vocab_size", 32000))
        max_pos = int(d.get("max_position_embeddings", 2048))
        rope_theta = float(d.get("rope_theta", 10000.0))
        rope_scaling = d.get("rope_scaling")
        rms_norm_eps = float(d.get("rms_norm_eps", 1e-5))

        # Special tokens
        bos_id = d.get("bos_token_id", 1)
        if isinstance(bos_id, list):
            bos_id = bos_id[0] if bos_id else 1
        eos_id = d.get("eos_token_id", 2)
        eos_token_ids = []
        if isinstance(eos_id, list):
            eos_token_ids = [int(x) for x in eos_id]
            eos_id = eos_id[0] if eos_id else 2
        elif eos_id is not None:
            eos_token_ids = [int(eos_id)]

        no_rope_layer_indices = [int(x) for x in (d.get("no_rope_layer_indices") or [])]

        tie_emb = bool(d.get("tie_word_embeddings", False))
        torch_dtype = str(d.get("torch_dtype", "float32"))
        model_type = str(d.get("model_type", "llama"))

        # Determine RoPE style:
        # - HuggingFace transformers models (transformers_version or rope_interleaved=False) use split halves (traditional=False)
        # - Internal test fixtures (M4B/M4C/M5/M6) use interleaved consecutive elements (traditional=True)
        if "rope_traditional" in d:
            rope_traditional = bool(d["rope_traditional"])
        elif "rope_interleaved" in d:
            rope_traditional = bool(d["rope_interleaved"])
        elif "transformers_version" in d:
            rope_traditional = False
        else:
            rope_traditional = True

        # Store unconsumed keys in extra
        num_local_experts = int(d.get("num_local_experts") or d.get("num_experts") or d.get("n_routed_experts") or 0)
        num_experts_per_tok = int(d.get("num_experts_per_tok") or d.get("num_experts_per_token") or d.get("top_k") or 0)
        moe_intermediate_size = int(d.get("moe_intermediate_size") or 0)

        known_keys = {
            "architectures", "model_type", "hidden_size", "num_attention_heads",
            "num_key_value_heads", "head_dim", "intermediate_size", "num_hidden_layers",
            "vocab_size", "max_position_embeddings", "rope_theta", "rope_scaling",
            "rms_norm_eps", "bos_token_id", "eos_token_id", "tie_word_embeddings",
            "torch_dtype", "rope_traditional", "num_local_experts", "num_experts",
            "n_routed_experts", "num_experts_per_tok", "num_experts_per_token",
            "top_k", "moe_intermediate_size", "no_rope_layer_indices",
        }
        extra = {k: v for k, v in d.items() if k not in known_keys}

        return cls(
            architecture=arch,
            model_type=model_type,
            architectures=archs,
            num_hidden_layers=num_hidden_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            vocab_size=vocab_size,
            max_position_embeddings=max_pos,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            rope_traditional=rope_traditional,
            rms_norm_eps=rms_norm_eps,
            bos_token_id=int(bos_id) if bos_id is not None else 1,
            eos_token_id=int(eos_id) if eos_id is not None else 2,
            eos_token_ids=eos_token_ids,
            no_rope_layer_indices=no_rope_layer_indices,
            num_local_experts=num_local_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            tie_word_embeddings=tie_emb,
            torch_dtype=torch_dtype,
            extra=extra,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ModelConfig:
        """Load ModelConfig from config.json or directory containing config.json."""
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        if not p.exists():
            raise FileNotFoundError(f"Configuration file not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
