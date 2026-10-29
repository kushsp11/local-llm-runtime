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
    ):
        self.model_path = str(model_path)
        self.multi_layer_decoder = None
        self.total_generated_tokens = 0

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            import mlx_lm
            logger.info("Loading MLX model via MLXModelAdapter from %s", self.model_path)
            self.model, self.tokenizer = mlx_lm.load(self.model_path)

        # Inspect model config for metadata
        self.is_moe = False
        try:
            cfg = getattr(self.model, "config", None)
            if cfg is not None:
                if getattr(cfg, "num_experts", 0) > 1 or getattr(cfg, "num_local_experts", 0) > 1:
                    self.is_moe = True
        except Exception:
            pass

    @classmethod
    def from_pretrained(cls, model_path: str | Path, **kwargs: Any) -> "MLXModelAdapter":
        return cls(model_path=model_path)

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

        try:
            stream_gen = mlx_lm.stream_generate(
                model=self.model,
                tokenizer=self.tokenizer,
                prompt=prompt_text,
                max_tokens=max_new_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
            )

            for res in stream_gen:
                self.total_generated_tokens += 1
                text = res.text
                if getattr(res, "finish_reason", None) == "length" and text.endswith("\ufffd"):
                    text = text.rstrip("\ufffd")
                if text:
                    yield text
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
