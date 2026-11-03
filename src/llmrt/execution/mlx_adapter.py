"""MLX Backend Adapter for models requiring specialized MLX kernels (e.g. Hybrid Linear Attention / SSM).

Enables models like Qwen3.8-27B (Qwen3_5ForConditionalGeneration), Qwen3.6-35B-A3B (Qwen3_5MoeForConditionalGeneration),
Mamba, and other hybrid architectures to run seamlessly within local-llm-runtime.
"""
from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any, Generator, Sequence

logger = logging.getLogger(__name__)


class MLXModelAdapter:
    """Wraps mlx_lm models to provide a CausalLM-compatible interface to LLMRTEngine."""

    def __init__(
        self,
        model_path: str | Path,
        model: Any = None,
        tokenizer: Any = None,
        device_capacity_bytes: int = 0,
        kv_budget_bytes: int | None = None,
    ):
        self.model_path = str(model_path)
        self.multi_layer_decoder = None
        self.total_generated_tokens = 0
        self.device_capacity_bytes = int(device_capacity_bytes or 0)
        self.kv_budget_bytes = int(kv_budget_bytes) if kv_budget_bytes else None

        # Apply device memory budget via MLX runtime
        if self.device_capacity_bytes > 0:
            try:
                import mlx.core as mx
                lim = self.device_capacity_bytes
                if hasattr(mx, "set_memory_limit"):
                    mx.set_memory_limit(lim)
                elif hasattr(mx.metal, "set_memory_limit"):
                    mx.metal.set_memory_limit(lim)
                c_lim = max(256 * 1024 * 1024, min(2 * 1024 * 1024 * 1024, int(lim * 0.10)))
                if hasattr(mx, "set_cache_limit"):
                    mx.set_cache_limit(c_lim)
                elif hasattr(mx.metal, "set_cache_limit"):
                    mx.metal.set_cache_limit(c_lim)
            except Exception:
                pass

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            import mlx_lm
            logger.info("Loading MLX model via MLXModelAdapter from %s (budget: %.2f GB, kv_budget: %s MB)",
                        self.model_path,
                        self.device_capacity_bytes / (1024 ** 3) if self.device_capacity_bytes else 0.0,
                        f"{self.kv_budget_bytes / (1024 ** 2):.1f}" if self.kv_budget_bytes else "unlimited")
            self.model, self.tokenizer = mlx_lm.load(self.model_path)

        # Inspect model config for metadata and estimate KV cache footprint
        self.is_moe = False
        self._bytes_per_kv_token = 0
        self.last_kv_tokens = 0
        self.last_kv_bytes = 0
        try:
            cfg = getattr(self.model, "config", None) or getattr(self.model, "args", None)
            if cfg is not None:
                if getattr(cfg, "num_experts", 0) > 1 or getattr(cfg, "num_local_experts", 0) > 1:
                    self.is_moe = True
                n_layers = getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layers", 28))
                n_kv_heads = getattr(cfg, "num_key_value_heads", getattr(cfg, "n_kv_heads", None))
                if n_kv_heads is None:
                    n_kv_heads = getattr(cfg, "num_attention_heads", getattr(cfg, "n_heads", 16))
                head_dim = getattr(cfg, "head_dim", None)
                if head_dim is None:
                    hidden = getattr(cfg, "hidden_size", getattr(cfg, "dim", 2048))
                    n_heads = getattr(cfg, "num_attention_heads", getattr(cfg, "n_heads", 16))
                    head_dim = hidden // n_heads if n_heads else 128
                # 2 for key + value, float16 (2 bytes per weight)
                self._bytes_per_kv_token = 2 * n_layers * n_kv_heads * head_dim * 2
        except Exception:
            pass

    @property
    def kv_stats(self) -> dict[str, Any]:
        return {
            "kv_budget_bytes": self.kv_budget_bytes,
            "kv_allocated_bytes": self.last_kv_bytes,
            "kv_resident_bytes": self.last_kv_bytes,
            "kv_pending_evict_bytes": 0,
            "kv_tokens_cached": self.last_kv_tokens,
        }

    @property
    def memory_stats(self) -> dict[str, Any]:
        return self.kv_stats

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        device_capacity_bytes: int = 0,
        kv_budget_bytes: int | None = None,
        **kwargs: Any,
    ) -> "MLXModelAdapter":
        return cls(
            model_path=model_path,
            device_capacity_bytes=device_capacity_bytes,
            kv_budget_bytes=kv_budget_bytes,
        )

    def generate_stream(
        self,
        prompt: str | Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        add_bos: bool = True,
        use_batched_prefill: bool = True,
        **kwargs: Any,
    ) -> Generator[str, None, None]:
        """Autoregressively generate tokens, yielding decoded text chunks in real time."""
        import mlx_lm
        from mlx_lm.sample_utils import make_sampler, make_logits_processors
        import mlx.core as mx

        try:
            if hasattr(mx, "synchronize"):
                mx.synchronize()
        except Exception:
            pass

        # Convert prompt sequence of token IDs to text if necessary
        if not isinstance(prompt, str):
            if hasattr(self.tokenizer, "decode"):
                prompt_text = self.tokenizer.decode(list(prompt))
            else:
                prompt_text = " ".join(str(t) for t in prompt)
        else:
            prompt_text = prompt

        sampler = make_sampler(
            temp=float(temperature) if temperature is not None else 0.0,
            top_p=float(top_p) if top_p is not None else 1.0,
            top_k=int(top_k) if top_k and top_k > 0 else 0,
        )
        logits_processors = (
            make_logits_processors(repetition_penalty=float(repetition_penalty))
            if repetition_penalty and repetition_penalty != 1.0
            else None
        )

        prompt_len = self.count_tokens(prompt_text)
        gen_count = 0

        max_allowed_kv_tokens = None
        if self.kv_budget_bytes and self._bytes_per_kv_token > 0:
            max_allowed_kv_tokens = max(1, self.kv_budget_bytes // self._bytes_per_kv_token)

        # 1. Enforce KV budget on incoming prompt
        if max_allowed_kv_tokens is not None and prompt_len >= max_allowed_kv_tokens:
            target_prompt_len = max(1, max_allowed_kv_tokens - 1)
            logger.warning(
                "Prompt length (%d tokens) exceeds or exhausts hybrid KV budget (%d tokens). Truncating prompt to %d tokens.",
                prompt_len,
                max_allowed_kv_tokens,
                target_prompt_len,
            )
            if hasattr(self.tokenizer, "encode") and hasattr(self.tokenizer, "decode"):
                try:
                    p_ids = self.tokenizer.encode(prompt_text)
                    p_ids = p_ids[-target_prompt_len:]
                    prompt_text = self.tokenizer.decode(p_ids)
                    prompt_len = len(p_ids)
                except Exception:
                    words = prompt_text.split()
                    prompt_text = " ".join(words[-target_prompt_len:])
                    prompt_len = target_prompt_len
            else:
                words = prompt_text.split()
                prompt_text = " ".join(words[-target_prompt_len:])
                prompt_len = target_prompt_len

        self.last_kv_tokens = prompt_len
        if self._bytes_per_kv_token > 0:
            self.last_kv_bytes = self.last_kv_tokens * self._bytes_per_kv_token

        effective_max_tokens = max_new_tokens
        if max_allowed_kv_tokens is not None:
            remaining_tokens = max_allowed_kv_tokens - prompt_len
            if remaining_tokens <= 0:
                return
            effective_max_tokens = min(max_new_tokens, remaining_tokens)

        try:
            stream_gen = mlx_lm.stream_generate(
                model=self.model,
                tokenizer=self.tokenizer,
                prompt=prompt_text,
                max_tokens=effective_max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
            )

            for res in stream_gen:
                self.total_generated_tokens += 1
                gen_count += 1
                self.last_kv_tokens = prompt_len + gen_count
                if self._bytes_per_kv_token > 0:
                    self.last_kv_bytes = self.last_kv_tokens * self._bytes_per_kv_token

                text = res.text
                if getattr(res, "finish_reason", None) == "length" and text.endswith("\ufffd"):
                    text = text.rstrip("\ufffd")
                if text:
                    yield text

                if max_allowed_kv_tokens and self.last_kv_tokens >= max_allowed_kv_tokens:
                    logger.warning(
                        "Hybrid model reached KV cache budget (%d bytes / %d tokens), terminating generation",
                        self.kv_budget_bytes,
                        max_allowed_kv_tokens,
                    )
                    break
        finally:
            try:
                if hasattr(mx, "synchronize"):
                    mx.synchronize()
            except Exception:
                pass

    def generate(
        self,
        prompt: str | Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        **kwargs: Any,
    ) -> list[int]:
        """Generate token IDs."""
        pieces = []
        for piece in self.generate_stream(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            **kwargs,
        ):
            pieces.append(piece)
        full_text = "".join(pieces)
        if hasattr(self.tokenizer, "encode"):
            return self.tokenizer.encode(full_text)
        return []

    def count_tokens(self, text: str) -> int:
        """Count tokens in text using the tokenizer."""
        if hasattr(self.tokenizer, "encode"):
            try:
                return len(self.tokenizer.encode(text))
            except Exception:
                pass
        return max(1, len(text.split()))

    def close(self) -> None:
        """Release underlying model weights and reset Metal peak allocations."""
        self.model = None
        self.tokenizer = None
        self.last_kv_tokens = 0
        self.last_kv_bytes = 0
        gc.collect()
        try:
            import mlx.core as mx
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            if hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()
            if hasattr(mx, "synchronize"):
                mx.synchronize()
        except Exception:
            pass
