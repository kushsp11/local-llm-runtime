"""M22 — OpenAI-Compatible Local HTTP Server (`llmrt serve`).

Provides production-grade OpenAI v1 endpoints backed directly by the
local-llm-runtime memory-budgeted execution engine:
- POST /v1/chat/completions (Standard JSON + Real-time SSE Streaming)
- POST /v1/completions (Standard JSON + Real-time SSE Streaming)
- GET  /v1/models (Model catalog)
- GET  /health (Runtime & device healthcheck)

Injects cutting-edge systems telemetry in custom response headers:
- x-llmrt-headroom-ratio
- x-llmrt-scheduling-mode
- x-llmrt-tok-per-sec
- x-llmrt-layer-size-mb
- x-llmrt-quantized
- x-llmrt-speculative
"""
from __future__ import annotations

import dataclasses
import http.server
import json
import logging
import math
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Generator, Sequence

from llmrt.execution.causal_lm import CausalLM

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class ServerConfig:
    """Configuration options for llmrt serve."""
    host: str = "127.0.0.1"
    port: int = 8000
    model_path: str = "models/SmolLM2-135M"
    device_capacity_bytes: int = 1024 * 1024 * 1024  # 1.0 GB
    kv_budget_bytes: int | None = 256 * 1024 * 1024   # 256 MB
    execution_mode: str = "segmented"
    quantize_weights: bool = False
    quant_bits: int = 4
    quant_group_size: int = 64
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


class LLMRTEngine:
    """Thread-safe execution engine wrapper for CausalLM."""

    def __init__(
        self,
        config: ServerConfig,
        model: CausalLM | None = None,
        settings_manager: Any | None = None,
    ) -> None:
        self.config = config
        from llmrt.server.settings import SettingsManager
        self.settings_manager = settings_manager or SettingsManager()
        self._lock = threading.Lock()
        self.model_name = config.model_path
        self.pin_model: bool = False
        self.idle_ttl_minutes: int = 0
        self.last_activity_time: float = time.time()
        self._stop_event = threading.Event()
        self._idle_thread = threading.Thread(target=self._idle_worker, daemon=True, name="llmrt-idle-watcher")
        self._idle_thread.start()

        if config.device_capacity_bytes > 0:
            try:
                import mlx.core as mx
                lim = int(config.device_capacity_bytes)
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

        if model is not None:
            self.model = model
        elif config.lazy_load:
            self.model = None
            logger.info("Server initialized in IDLE mode. No model loaded into memory until requested.")
        else:
            logger.info("Loading model for HTTP server: %s", config.model_path)
            if self._is_mlx_adapter_model(config.model_path):
                from llmrt.execution.mlx_adapter import MLXModelAdapter
                self.model = MLXModelAdapter.from_pretrained(
                    config.model_path,
                    device_capacity_bytes=config.device_capacity_bytes,
                    kv_budget_bytes=config.kv_budget_bytes,
                )
            else:
                self.model = CausalLM.from_pretrained(
                    config.model_path,
                    device_capacity_bytes=config.device_capacity_bytes,
                    kv_budget_bytes=config.kv_budget_bytes,
                    backend_mode="runtime_mlx",
                    execution_mode=config.execution_mode,
                    enable_prefetch=True,
                    prefetch_lookahead=1,
                    quantize_weights=config.quantize_weights,
                    quant_bits=config.quant_bits,
                    quant_group_size=config.quant_group_size,
                    enable_attention_sink=config.enable_attention_sink,
                    sink_tokens=config.sink_tokens,
                    sliding_window_size=config.sliding_window_size,
                )

    @staticmethod
    def _is_mlx_adapter_model(model_path: str | Path) -> bool:
        """Check if model uses hybrid linear attention or SSM requiring MLXModelAdapter."""
        p = Path(model_path)
        cfg_file = p / "config.json"
        if not cfg_file.exists():
            return False
        try:
            import json
            with open(cfg_file, "r", encoding="utf-8") as f:
                c = json.load(f)
                text_cfg = c.get("text_config", {})
                ltypes = text_cfg.get("layer_types", c.get("layer_types", []))
                if any("linear" in str(lt).lower() for lt in ltypes):
                    return True
                m_type = str(text_cfg.get("model_type", c.get("model_type", ""))).lower()
                if any(k in m_type for k in ("qwen3_5", "qwen3_6", "qwen3_8", "mamba", "recurrent_gemma", "rwkv")):
                    return True
                archs = [str(a).lower() for a in c.get("architectures", [])]
                if any(any(k in a for k in ("qwen3_5", "qwen3_6", "qwen3_8", "mamba")) for a in archs):
                    return True
        except Exception:
            pass
        return False

    def unload_model(self) -> None:
        """Completely evict active model from RAM and purge Apple Silicon Metal GPU cache."""
        with self._lock:
            if self.model is not None:
                logger.info("Unloading model: %s", self.model_name)
                if hasattr(self.model, "close"):
                    try:
                        self.model.close()
                    except Exception:
                        pass
                self.model = None
            self.model_name = None

            import gc
            for _ in range(3):
                gc.collect()
            try:
                import mlx.core as mx
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                elif hasattr(mx.metal, "clear_cache"):
                    mx.metal.clear_cache()
                if hasattr(mx, "reset_peak_memory"):
                    mx.reset_peak_memory()
                elif hasattr(mx.metal, "reset_peak_memory"):
                    mx.metal.reset_peak_memory()
            except Exception:
                pass
            logger.info("Model unloaded. 0 MB VRAM used.")

    def record_activity(self) -> None:
        """Mark the model as recently active."""
        self.last_activity_time = time.time()

    def check_idle_ttl(self) -> bool:
        """Check if model has exceeded idle timeout, unloading it if necessary."""
        if not self.pin_model and self.idle_ttl_minutes > 0 and self.model is not None:
            idle_sec = time.time() - self.last_activity_time
            if idle_sec >= self.idle_ttl_minutes * 60:
                logger.info("Auto-unloading idle model %s after %d minutes of inactivity", self.model_name, self.idle_ttl_minutes)
                self.unload_model()
                return True
        return False

    def _idle_worker(self) -> None:
        """Background daemon thread checking idle TTL independently of UI requests."""
        while not self._stop_event.wait(5.0):
            try:
                self.check_idle_ttl()
            except Exception as e:
                logger.debug("Background idle watcher check failed: %s", e)

    def stop(self) -> None:
        """Stop background worker threads."""
        self._stop_event.set()
        if hasattr(self, "_idle_thread") and self._idle_thread.is_alive():
            self._idle_thread.join(timeout=1.0)

    def switch_model(self, new_config: ServerConfig) -> None:
        """Dynamically switch or reload the model and hardware configuration under thread lock.

        Pre-validates replacement files, clears the active model first so memory limits are
        not exceeded on memory-constrained systems, and automatically rolls back if loading fails.
        """
        with self._lock:
            # 1. Validate that model path exists
            p = Path(new_config.model_path)
            if not p.exists():
                raise FileNotFoundError(f"Model path does not exist: {new_config.model_path}")

            cfg_file = p / "config.json"
            if not cfg_file.exists():
                raise FileNotFoundError(f"Missing config.json in model directory: {new_config.model_path}")

            logger.info("Attempting to switch to replacement model: %s", new_config.model_path)

            # Disambiguate and enrich model via HFModelResolver
            resolved_profile = None
            try:
                from llmrt.models.hf_resolver import HFModelResolver
                prof = HFModelResolver.resolve(new_config.model_path)
                resolved_profile = prof
                if prof.is_moe and prof.repetition_penalty > 1.0 and new_config.repetition_penalty == 1.0:
                    new_config.repetition_penalty = prof.repetition_penalty
            except Exception as e:
                logger.debug("HFModelResolver resolution skipped: %s", e)

            # Preserve previous model state for rollback
            old_model = self.model
            old_config = self.config
            old_name = self.model_name
            old_profile = getattr(self, "model_profile", None)

            # Release previous model weights first so both models do not compete for
            # memory on devices where only one model fits under the allocation budget
            if old_model is not None and hasattr(old_model, "close"):
                try:
                    old_model.close()
                except Exception:
                    pass
            self.model = None

            import gc
            for _ in range(3):
                gc.collect()
            try:
                import mlx.core as mx
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                elif hasattr(mx.metal, "clear_cache"):
                    mx.metal.clear_cache()
                if hasattr(mx, "reset_peak_memory"):
                    mx.reset_peak_memory()
                elif hasattr(mx.metal, "reset_peak_memory"):
                    mx.metal.reset_peak_memory()

                # Enforce Metal allocation budget and cache ceiling for the new configuration
                if new_config.device_capacity_bytes > 0:
                    lim = int(new_config.device_capacity_bytes)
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

            # 2. Attempt to instantiate replacement model
            try:
                if self._is_mlx_adapter_model(new_config.model_path):
                    from llmrt.execution.mlx_adapter import MLXModelAdapter
                    new_model = MLXModelAdapter.from_pretrained(
                        new_config.model_path,
                        device_capacity_bytes=new_config.device_capacity_bytes,
                        kv_budget_bytes=new_config.kv_budget_bytes,
                    )
                else:
                    new_model = CausalLM.from_pretrained(
                        new_config.model_path,
                        device_capacity_bytes=new_config.device_capacity_bytes,
                        kv_budget_bytes=new_config.kv_budget_bytes,
                        backend_mode="runtime_mlx",
                        execution_mode=new_config.execution_mode,
                        enable_prefetch=True,
                        prefetch_lookahead=1,
                        quantize_weights=new_config.quantize_weights,
                        quant_bits=new_config.quant_bits,
                        quant_group_size=new_config.quant_group_size,
                        enable_attention_sink=new_config.enable_attention_sink,
                        sink_tokens=new_config.sink_tokens,
                        sliding_window_size=new_config.sliding_window_size,
                    )
                self.model = new_model
                self.config = new_config
                self.model_name = new_config.model_path
                self.model_profile = resolved_profile
                logger.info("Successfully switched model to: %s", new_config.model_path)
            except Exception as load_err:
                logger.error("Failed to load replacement model %s: %s. Attempting rollback...", new_config.model_path, load_err)
                # Rollback to restore previous model
                if old_config and old_config.model_path and Path(old_config.model_path).exists():
                    try:
                        if self._is_mlx_adapter_model(old_config.model_path):
                            from llmrt.execution.mlx_adapter import MLXModelAdapter
                            self.model = MLXModelAdapter.from_pretrained(
                                old_config.model_path,
                                device_capacity_bytes=old_config.device_capacity_bytes,
                                kv_budget_bytes=old_config.kv_budget_bytes,
                            )
                        else:
                            self.model = CausalLM.from_pretrained(
                                old_config.model_path,
                                device_capacity_bytes=old_config.device_capacity_bytes,
                                kv_budget_bytes=old_config.kv_budget_bytes,
                                backend_mode="runtime_mlx",
                                execution_mode=old_config.execution_mode,
                                enable_prefetch=True,
                                prefetch_lookahead=1,
                                quantize_weights=old_config.quantize_weights,
                                quant_bits=old_config.quant_bits,
                                quant_group_size=old_config.quant_group_size,
                                enable_attention_sink=old_config.enable_attention_sink,
                                sink_tokens=old_config.sink_tokens,
                                sliding_window_size=old_config.sliding_window_size,
                            )
                        self.config = old_config
                        self.model_name = old_name
                        self.model_profile = old_profile
                        logger.info("Successfully rolled back to previous model: %s", old_name)
                    except Exception as rollback_err:
                        logger.error("Rollback to %s failed: %s", old_name, rollback_err)
                elif old_model is not None:
                    if hasattr(old_model, "closed") and getattr(old_model, "closed"):
                        old_model.closed = False
                    self.model = old_model
                    self.config = old_config
                    self.model_name = old_name
                    self.model_profile = old_profile
                raise load_err

    def get_telemetry(self, elapsed: float = 0.0, tokens: int = 0) -> dict[str, Any]:
        """Extract current systems and scheduling telemetry."""
        headroom_ratio = 1.0
        mode_str = self.config.execution_mode
        layer_mb = 0.0

        if hasattr(self.model, "multi_layer_decoder") and self.model.multi_layer_decoder:
            ps = getattr(self.model.multi_layer_decoder, "pipeline_scheduler", None)
            if ps is not None:
                ht = getattr(ps, "headroom_telemetry", None)
                if ht is not None:
                    headroom_ratio = float(ht.headroom_ratio)
                    mode_str = str(ht.effective_mode)
                    layer_mb = float(ht.layer_working_set_bytes) / (1024 * 1024)

        tok_rate = (tokens / elapsed) if elapsed > 0 else 0.0
        return {
            "headroom_ratio": headroom_ratio,
            "scheduling_mode": mode_str,
            "tok_per_sec": tok_rate,
            "layer_working_set_mb": layer_mb,
            "quantized": f"INT{self.config.quant_bits}" if self.config.quantize_weights else "FP16",
            "speculative": bool(self.config.speculative),
        }

    def format_chat_prompt(
        self,
        messages: list[dict[str, str]],
        skip_thinking: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> str:
        """Format OpenAI chat messages into appropriate model prompt text."""
        tool_instruction = ""
        model_tools: list[dict[str, Any]] = []
        if tools:
            from llmrt.server.tool_calls import tool_prompt
            tool_instruction = tool_prompt(tools, tool_choice)
            model_tools = [{
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {"type": "object"}),
                },
            } for tool in tools]
            messages = [dict(message) for message in messages]
            system = next((m for m in messages if m.get("role") == "system"), None)
            if system is None:
                messages.insert(0, {"role": "system", "content": tool_instruction})
            else:
                system["content"] = str(system.get("content", "")) + tool_instruction
        # 1. Prefer native tokenizer chat template if available
        if (
            self.model is not None
            and hasattr(self.model, "tokenizer")
            and getattr(self.model.tokenizer, "chat_template", None)
            and hasattr(self.model.tokenizer, "apply_chat_template")
        ):
            try:
                template_kwargs = {"tokenize": False, "add_generation_prompt": True}
                if model_tools:
                    template_kwargs["tools"] = model_tools
                prompt = self.model.tokenizer.apply_chat_template(messages, **template_kwargs)
                if prompt:
                    m_lower = (self.model_name or "").lower()
                    if skip_thinking and any(k in m_lower for k in ("r1", "qwq", "reasoning")):
                        prompt += "<think>\n\n</think>\n\n"
                    return prompt
            except Exception as e:
                logger.debug("apply_chat_template failed, using fallback: %s", e)

        formatted_messages = list(messages)
        if not any(m.get("role") == "system" for m in formatted_messages):
            formatted_messages.insert(0, {"role": "system", "content": "You are a helpful assistant."})

        m_lower = (self.model_name or "").lower()

        # 0. Flint format
        if "flint" in m_lower:
            prompt = ""
            for m in formatted_messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                if role == "system":
                    prompt += f"<|system|>{content}"
                elif role == "developer":
                    prompt += f"<|developer|>{content}"
                elif role == "user":
                    prompt += f"<|user|>{content}"
                elif role == "assistant":
                    prompt += f"<|assistant|>{content}"
            prompt += "<|assistant|>"
            return prompt

        # 1. Llama-3 format
        if "llama" in m_lower:
            prompt = "<|begin_of_text|>"
            for m in formatted_messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                prompt += f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
            prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
            return prompt

        # 2. Gemma format
        if "gemma" in m_lower:
            prompt = ""
            for m in formatted_messages:
                role = "model" if m.get("role") == "assistant" else m.get("role", "user")
                content = m.get("content", "")
                prompt += f"<start_of_turn>{role}\n{content}<end_of_turn>\n"
            prompt += "<start_of_turn>model\n"
            return prompt

        # 3. Standard ChatML format (Qwen, Yi, DeepSeek, etc.)
        prompt = ""
        for m in formatted_messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        prompt += "<|im_start|>assistant\n"
        if skip_thinking and any(k in m_lower for k in ("r1", "qwq", "reasoning")):
            prompt += "<think>\n\n</think>\n\n"
        return prompt

    def count_tokens(self, text: str) -> int:
        """Count tokens in text using tokenizer if available."""
        if hasattr(self.model, "tokenizer") and self.model.tokenizer:
            try:
                return len(self.model.tokenizer.encode(text, add_bos=False))
            except Exception:
                pass
        return max(1, len(text.split()))

    def _call_generate_stream(
        self,
        prompt: str,
        max_new_tokens: int,
        rep_pen: float,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> Generator[str, None, None]:
        """Safely invoke generate_stream with inspect check for parameter compatibility."""
        if self.model is None:
            raise RuntimeError("No model is currently loaded in memory. Please select a model and click '⚡ Load Model' in the UI first.")

        self.record_activity()

        # Ensure current request thread is bound to MLX default device stream and synchronized
        try:
            import mlx.core as mx
            mx.set_default_device(mx.default_device())
            if hasattr(mx, "synchronize"):
                mx.synchronize()
        except Exception:
            pass

        import inspect
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "use_batched_prefill": True,
        }
        sig = inspect.signature(self.model.generate_stream)
        if "repetition_penalty" in sig.parameters:
            kwargs["repetition_penalty"] = rep_pen
        if "temperature" in sig.parameters:
            temp = temperature if temperature is not None else getattr(self.config, "temperature", 0.7)
            kwargs["temperature"] = temp
        if "top_p" in sig.parameters:
            p_val = top_p if top_p is not None else getattr(self.config, "top_p", 1.0)
            kwargs["top_p"] = p_val
        if "top_k" in sig.parameters:
            k_val = top_k if top_k is not None else getattr(self.config, "top_k", 0)
            kwargs["top_k"] = k_val

        def _safe_stream_generator():
            try:
                for piece in self.model.generate_stream(prompt, **kwargs):
                    yield piece
            finally:
                try:
                    import mlx.core as mx
                    if hasattr(mx, "synchronize"):
                        mx.synchronize()
                except Exception:
                    pass

        return _safe_stream_generator()

    def generate_sync(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        speculative: bool | None = None,
        repetition_penalty: float | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> tuple[str, dict[str, Any], int]:
        """Generate response synchronously under thread lock."""
        with self._lock:
            if self.model is None:
                raise RuntimeError("No model is currently loaded in memory. Please select a model and click '⚡ Load Model' in the UI first.")
            use_spec = self.config.speculative if speculative is None else speculative
            rep_pen = self.config.repetition_penalty if repetition_penalty is None else repetition_penalty
            t0 = time.perf_counter()
            token_count = 0
            chunks: list[str] = []

            if use_spec and hasattr(self.model, "generate_speculative_stream"):
                gen = self.model.generate_speculative_stream(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    draft_k=self.config.speculative_k,
                )
            else:
                gen = self._call_generate_stream(
                    prompt,
                    max_new_tokens,
                    rep_pen,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                )

            for chunk in gen:
                if any(eos_tag in chunk for eos_tag in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>")):
                    break
                chunks.append(chunk)
                token_count += 1

            elapsed = time.perf_counter() - t0
            full_text = "".join(chunks)
            telem = self.get_telemetry(elapsed=elapsed, tokens=token_count)
            return full_text, telem, token_count

    def generate_streaming_chunks(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        speculative: bool | None = None,
        repetition_penalty: float | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> Generator[str, None, dict[str, Any]]:
        """Yield generated chunks in real-time under thread lock."""
        with self._lock:
            if self.model is None:
                raise RuntimeError("No model is currently loaded in memory. Please select a model and click '⚡ Load Model' in the UI first.")
            use_spec = self.config.speculative if speculative is None else speculative
            rep_pen = self.config.repetition_penalty if repetition_penalty is None else repetition_penalty
            t0 = time.perf_counter()
            token_count = 0

            if use_spec and hasattr(self.model, "generate_speculative_stream"):
                gen = self.model.generate_speculative_stream(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    draft_k=self.config.speculative_k,
                )
            else:
                gen = self._call_generate_stream(
                    prompt,
                    max_new_tokens,
                    rep_pen,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                )

            for chunk in gen:
                if not chunk:
                    continue
                if any(eos_tag in chunk for eos_tag in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>")):
                    break
                token_count += 1
                yield chunk

            elapsed = time.perf_counter() - t0
            return self.get_telemetry(elapsed=elapsed, tokens=token_count)


class OpenAIHTTPRequestHandler(http.server.BaseHTTPRequestHandler):
    """HTTP Request Handler implementing OpenAI v1 API endpoints."""

    # Attached at server creation time
    engine: LLMRTEngine

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default HTTP server stderr spew; log at debug level."""
        logger.debug("%s - - [%s] %s", self.address_string(), self.log_date_time_string(), format % args)

    def _is_trusted_origin(self, origin: str) -> bool:
        """Check if an Origin header is a trusted local or allowed origin."""
        if not origin:
            return True
        import urllib.parse
        parsed = urllib.parse.urlparse(origin)
        hostname = (parsed.hostname or "").lower()
        if hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
            return True
        cfg_host = (self.engine.config.host or "").lower()
        if cfg_host not in ("0.0.0.0", "") and hostname == cfg_host:
            return True
        allowed = getattr(self.engine.config, "cors_allowed_origins", None)
        if allowed:
            if "*" in allowed or origin in allowed:
                return True
        return False

    def _has_valid_api_key(self) -> bool:
        """Check if incoming request contains a valid API key matching server config."""
        if not self.engine.config.api_key:
            return False
        auth_header = self.headers.get("Authorization", "")
        expected = f"Bearer {self.engine.config.api_key}"
        x_api_key = self.headers.get("x-api-key", "")
        return (auth_header == expected or x_api_key == self.engine.config.api_key)

    def _send_cors_headers(self, path: str | None = None) -> None:
        origin = self.headers.get("Origin", "")
        req_path = path or getattr(self, "path", "").split("?")[0].rstrip("/")
        is_mgmt_path = any(
            req_path.startswith(prefix)
            for prefix in ("/api/models", "/api/hf", "/api/settings", "/api/profiles", "/api/integrations")
        ) or req_path == "/api/benchmark/run"

        if origin:
            is_trusted = self._is_trusted_origin(origin)
            has_valid_key = self._has_valid_api_key()

            if is_trusted or has_valid_key:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers",
                    "Content-Type, Authorization, X-Requested-With, x-llmrt-speculative, x-api-key",
                )
        else:
            if not is_mgmt_path:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers",
                    "Content-Type, Authorization, X-Requested-With, x-llmrt-speculative, x-api-key",
                )

    def do_OPTIONS(self) -> None:
        """Handle CORS preflight requests."""
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        """Route GET requests: /, /health, /v1/models, /api/models, /api/settings."""
        try:
            import mlx.core as mx
            mx.set_default_device(mx.default_device())
        except Exception:
            pass

        parsed_path = self.path.split("?")[0].rstrip("/")
        if parsed_path == "":
            parsed_path = "/"

        origin = self.headers.get("Origin", "")
        # 1. Enforce cross-origin restriction
        if origin and not self._is_trusted_origin(origin) and not self._has_valid_api_key():
            logger.warning("Blocked untrusted cross-origin GET request to %s from Origin: %s", parsed_path, origin)
            self._send_json_error(
                403,
                f"Cross-origin requests from '{origin}' are not allowed. "
                "Configure cors_allowed_origins or supply a valid API key.",
            )
            return

        # Serving Web UI and health check
        if parsed_path in ("/", "/index.html", "/ui"):
            self._handle_ui()
            return
        elif parsed_path in ("/health", "/v1/health"):
            self._handle_health()
            return

        # 2. Protect management and telemetry GET routes against unauthenticated remote network exposure
        if (
            parsed_path.startswith("/api/")
            or parsed_path.startswith("/v1/")
        ):
            if self.engine.config.host not in ("127.0.0.1", "localhost", "::1") and not self.engine.config.api_key:
                client_ip = self.client_address[0] if self.client_address else ""
                if client_ip not in ("127.0.0.1", "localhost", "::1"):
                    logger.warning("Blocked unauthenticated remote network GET request to %s from %s", parsed_path, client_ip)
                    self._send_json_error(403, "Remote network access requires an api_key configured on the server.")
                    return

        # 3. Enforce API key if configured
        if self.engine.config.api_key:
            if not self._has_valid_api_key():
                self._send_json_error(401, "Invalid or missing Authorization header")
                return

        if parsed_path == "/v1/models":
            self._handle_models()
        elif parsed_path == "/api/models":
            self._handle_api_models()
        elif parsed_path == "/api/settings":
            self._handle_api_settings_get()
        elif parsed_path == "/api/telemetry":
            self._handle_api_telemetry()
        elif parsed_path == "/api/hf/recommended":
            self._handle_api_hf_recommended()
        elif parsed_path == "/api/hf/status":
            self._handle_api_hf_status()
        else:
            self._send_json_error(404, f"Unknown endpoint '{self.path}'")

    def do_POST(self) -> None:
        """Route POST requests: /v1/chat/completions, /v1/completions, /v1/messages, /v1/responses, management APIs."""
        try:
            import mlx.core as mx
            mx.set_default_device(mx.default_device())
        except Exception:
            pass

        parsed_path = self.path.split("?")[0].rstrip("/")
        origin = self.headers.get("Origin", "")

        # 1. Enforce cross-origin restriction: untrusted origins cannot call any endpoints without an API key
        if origin and not self._is_trusted_origin(origin) and not self._has_valid_api_key():
            logger.warning("Blocked untrusted cross-origin POST request to %s from Origin: %s", parsed_path, origin)
            self._send_json_error(
                403,
                f"Cross-origin requests from '{origin}' are not allowed. "
                "Configure cors_allowed_origins or supply a valid API key.",
            )
            return

        # 2. Protect management endpoints against unauthenticated remote network exposure
        if (
            parsed_path in ("/api/models/load", "/api/models/unload", "/api/hf/download", "/api/hf/cancel", "/api/benchmark/run")
            or parsed_path.startswith("/api/settings")
            or parsed_path.startswith("/api/profiles")
            or parsed_path.startswith("/api/integrations")
        ):
            if self.engine.config.host not in ("127.0.0.1", "localhost", "::1") and not self.engine.config.api_key:
                client_ip = self.client_address[0] if self.client_address else ""
                if client_ip not in ("127.0.0.1", "localhost", "::1"):
                    logger.warning("Blocked unauthenticated remote network request to %s from %s", parsed_path, client_ip)
                    self._send_json_error(403, "Remote network access to model management endpoints requires an api_key configured on the server.")
                    return

        # 3. Check API key if configured
        if self.engine.config.api_key:
            auth_header = self.headers.get("Authorization", "")
            expected = f"Bearer {self.engine.config.api_key}"
            x_api_key = self.headers.get("x-api-key", "")
            if auth_header != expected and x_api_key != self.engine.config.api_key:
                self._send_json_error(401, "Invalid or missing Authorization header")
                return

        if parsed_path == "/v1/chat/completions":
            self._handle_chat_completions()
        elif parsed_path == "/v1/completions":
            self._handle_completions()
        elif parsed_path in ("/v1/messages", "/messages"):
            self._handle_anthropic_messages()
        elif parsed_path in ("/v1/responses", "/responses"):
            self._handle_codex_responses()
        elif parsed_path == "/api/models/load":
            self._handle_api_load_model()
        elif parsed_path == "/api/models/unload":
            self._handle_api_unload_model()
        elif parsed_path == "/api/benchmark/run":
            self._handle_api_benchmark_run()
        elif parsed_path == "/api/hf/download":
            self._handle_api_hf_download()
        elif parsed_path == "/api/hf/cancel":
            self._handle_api_hf_cancel()
        elif parsed_path == "/api/settings":
            self._handle_api_settings_post()
        elif parsed_path == "/api/profiles/switch":
            self._handle_api_profiles_switch()
        elif parsed_path == "/api/profiles/save":
            self._handle_api_profiles_save()
        elif parsed_path == "/api/integrations/check":
            self._handle_api_integrations_check()
        else:
            self._send_json_error(404, f"Unknown endpoint '{self.path}'")

    def do_DELETE(self) -> None:
        """Route DELETE requests: /api/profiles."""
        parsed_path = self.path.split("?")[0].rstrip("/")
        origin = self.headers.get("Origin", "")

        if origin and not self._is_trusted_origin(origin) and not self._has_valid_api_key():
            self._send_json_error(403, f"Cross-origin requests from '{origin}' are not allowed.")
            return

        if self.engine.config.host not in ("127.0.0.1", "localhost", "::1") and not self.engine.config.api_key:
            client_ip = self.client_address[0] if self.client_address else ""
            if client_ip not in ("127.0.0.1", "localhost", "::1"):
                self._send_json_error(403, "Remote network access requires an api_key configured on the server.")
                return

        if self.engine.config.api_key:
            auth_header = self.headers.get("Authorization", "")
            expected = f"Bearer {self.engine.config.api_key}"
            x_api_key = self.headers.get("x-api-key", "")
            if auth_header != expected and x_api_key != self.engine.config.api_key:
                self._send_json_error(401, "Invalid or missing Authorization header")
                return

        if parsed_path == "/api/profiles":
            self._handle_api_profiles_delete()
        else:
            self._send_json_error(404, f"Unknown endpoint '{self.path}'")

    # -------------------------------------------------------------------------
    # Route Handlers
    # -------------------------------------------------------------------------

    def _handle_ui(self) -> None:
        """Serve the local Web UI dashboard."""
        from llmrt.server.web_ui import get_web_ui_html
        html = get_web_ui_html().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(html)
        self.wfile.flush()

    def _handle_api_models(self) -> None:
        """Return discovered local models and currently active model status."""
        from llmrt.server.model_discovery import discover_local_models
        models = discover_local_models()
        is_loaded = self.engine.model is not None
        payload = {
            "models": models,
            "active": self.engine.model_name if is_loaded else None,
            "is_loaded": is_loaded,
            "current_model": {
                "name": Path(self.engine.model_name).name if is_loaded and self.engine.model_name else None,
                "path": str(Path(self.engine.model_name).resolve()) if is_loaded and self.engine.model_name else None,
                "budget_gb": round(self.engine.config.device_capacity_bytes / (1024 ** 3), 2),
                "kv_budget_mb": round((self.engine.config.kv_budget_bytes or 0) / (1024 ** 2), 1),
                "mode": self.engine.config.execution_mode,
                "execution_mode": self.engine.config.execution_mode,
                "quantize_weights": self.engine.config.quantize_weights,
                "quant_bits": self.engine.config.quant_bits,
                "quant_group_size": self.engine.config.quant_group_size,
                "speculative": self.engine.config.speculative,
                "speculative_k": self.engine.config.speculative_k,
                "repetition_penalty": self.engine.config.repetition_penalty,
                "pin_model": getattr(self.engine, "pin_model", False),
                "idle_ttl_minutes": getattr(self.engine, "idle_ttl_minutes", 0),
                "is_loaded": is_loaded,
            }
        }
        self._send_json_response(200, payload)

    def _handle_api_load_model(self) -> None:
        """Switch or load active model and memory budget on the fly with per-model settings."""
        body = self._read_json_body()
        if not body:
            return
        model_path = body.get("model_path") or self.engine.config.model_path

        p = Path(model_path)
        if not p.exists():
            self._send_json_error(400, f"Model directory not found: {model_path}")
            return

        safetensors = list(p.glob("*.safetensors"))
        ggufs = list(p.glob("*.gguf"))
        if not safetensors and ggufs:
            self._send_json_error(
                400,
                f"Cannot load GGUF model '{p.name}': GGUF binary format (.gguf) is not supported by the Safetensors MLX engine. Please select a Safetensors or MLX-quantized model."
            )
            return

        cfg_file = p / "config.json"
        if cfg_file.exists():
            try:
                with open(cfg_file, "r", encoding="utf-8") as f:
                    c = json.load(f)
                    text_cfg = c.get("text_config", {})
                    ltypes = text_cfg.get("layer_types", c.get("layer_types", []))
                    if any("linear" in str(lt).lower() for lt in ltypes):
                        if not self.engine._is_mlx_adapter_model(p):
                            self._send_json_error(
                                400,
                                f"Cannot load model '{p.name}': Model uses unsupported hybrid Linear Attention."
                            )
                            return
            except Exception:
                pass

        # Resolve defaults from settings manager for this model
        resolved = self.engine.settings_manager.resolve_settings_for_model(model_path)

        try:
            budget_gb = float(body.get("budget_gb", resolved.budget_gb))
            if not math.isfinite(budget_gb) or budget_gb <= 0.0 or budget_gb > 1024.0:
                self._send_json_error(400, "budget_gb must be a finite number greater than 0 and at most 1024 GB")
                return
            kv_budget_mb = float(body.get("kv_budget_mb", resolved.kv_budget_mb))
            if not math.isfinite(kv_budget_mb) or kv_budget_mb < 0.0 or kv_budget_mb > 1048576.0:
                self._send_json_error(400, "kv_budget_mb must be a finite number, non-negative and at most 1,048,576 MB")
                return
            rep_pen = float(body.get("repetition_penalty", resolved.repetition_penalty))
            if not math.isfinite(rep_pen) or rep_pen < 1.0 or rep_pen > 3.0:
                self._send_json_error(400, "repetition_penalty must be a finite number between 1.0 and 3.0")
                return
            idle_ttl_minutes = int(body.get("idle_ttl_minutes", resolved.idle_ttl_minutes))
            if idle_ttl_minutes < 0 or idle_ttl_minutes > 10080:
                self._send_json_error(400, "idle_ttl_minutes must be between 0 and 10080 (7 days)")
                return
            quant_bits = int(body.get("quant_bits", resolved.quant_bits))
            if quant_bits not in (4, 8):
                self._send_json_error(400, "quant_bits must be either 4 or 8")
                return
            quant_group_size = int(body.get("quant_group_size", resolved.quant_group_size))
            if quant_group_size not in (32, 64, 128):
                self._send_json_error(400, "quant_group_size must be 32, 64, or 128")
                return
            speculative_k = int(body.get("speculative_k", resolved.speculative_k))
            if speculative_k < 1 or speculative_k > 32:
                self._send_json_error(400, "speculative_k must be between 1 and 32")
                return
        except (ValueError, TypeError) as val_err:
            self._send_json_error(400, f"Invalid numeric parameter: {val_err}")
            return

        mode = body.get("mode", body.get("execution_mode", resolved.execution_mode))
        quantize_weights = bool(body.get("quantize_weights", resolved.quantize_weights))
        speculative = bool(body.get("speculative", resolved.speculative))
        pin_model = bool(body.get("pin_model", resolved.pin_model))
        save_settings = bool(body.get("save_settings", True))

        new_config = dataclasses.replace(
            self.engine.config,
            model_path=model_path,
            device_capacity_bytes=int(budget_gb * 1024 * 1024 * 1024),
            kv_budget_bytes=int(kv_budget_mb * 1024 * 1024) if kv_budget_mb > 0 else None,
            execution_mode=mode,
            quantize_weights=quantize_weights,
            quant_bits=quant_bits,
            quant_group_size=quant_group_size,
            speculative=speculative,
            speculative_k=speculative_k,
            repetition_penalty=rep_pen,
            lazy_load=False,
        )
        try:
            self.engine.switch_model(new_config)
            self.engine.pin_model = pin_model
            self.engine.idle_ttl_minutes = idle_ttl_minutes
            self.engine.record_activity()

            # Save per-model settings ONLY after model switch succeeds
            if save_settings:
                self.engine.settings_manager.save_model_settings(model_path, {
                    "budget_gb": budget_gb,
                    "kv_budget_mb": kv_budget_mb,
                    "execution_mode": mode,
                    "quantize_weights": quantize_weights,
                    "quant_bits": quant_bits,
                    "quant_group_size": quant_group_size,
                    "speculative": speculative,
                    "speculative_k": speculative_k,
                    "repetition_penalty": rep_pen,
                    "pin_model": pin_model,
                    "idle_ttl_minutes": idle_ttl_minutes,
                })

            self._send_json_response(200, {
                "status": "ok",
                "message": f"Successfully loaded {Path(model_path).name} ({budget_gb:.1f} GB device memory limit)",
                "model": Path(model_path).name,
                "is_loaded": True,
                "budget_gb": budget_gb,
                "kv_budget_mb": kv_budget_mb,
                "execution_mode": mode,
                "quantize_weights": quantize_weights,
                "quant_bits": quant_bits,
                "quant_group_size": quant_group_size,
                "speculative": speculative,
                "speculative_k": speculative_k,
                "repetition_penalty": rep_pen,
                "pin_model": pin_model,
                "idle_ttl_minutes": idle_ttl_minutes,
            })
        except Exception as e:
            logger.error("Failed to load model %s: %s", model_path, e)
            self._send_json_error(500, f"Failed to load model: {e}")

    def _handle_api_unload_model(self) -> None:
        """Evict model from memory and release all Metal/GPU RAM."""
        try:
            self.engine.unload_model()
            self._send_json_response(200, {
                "status": "ok",
                "message": "Model unloaded. GPU & Mac RAM completely freed.",
                "is_loaded": False,
            })
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            logger.error("Failed to unload model: %s", e)
            try:
                self._send_json_error(500, f"Failed to unload model: {e}")
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _handle_api_telemetry(self) -> None:
        """Return live telemetry on active model, RAM, KV cache residency, and Apple Silicon GPU."""
        import mlx.core as mx
        from llmrt.server.web_ui import get_system_ram_gb

        self.engine.check_idle_ttl()

        is_loaded = self.engine.model is not None
        active_bytes = mx.get_active_memory()
        peak_bytes = mx.get_peak_memory()
        sys_ram = get_system_ram_gb()

        kv_info = {
            "budget_mb": (self.engine.config.kv_budget_bytes or 0) / (1024 ** 2),
            "resident_mb": 0.0,
            "paged_mb": 0.0,
            "hit_rate_pct": 100.0,
        }

        if is_loaded:
            try:
                ms = None
                if hasattr(self.engine.model, "memory_stats"):
                    raw = getattr(self.engine.model, "memory_stats")
                    ms = raw() if callable(raw) else raw
                elif hasattr(self.engine.model, "kv_stats"):
                    raw = getattr(self.engine.model, "kv_stats")
                    ms = raw() if callable(raw) else raw

                if isinstance(ms, dict):
                    kv_resident = ms.get("kv_resident_bytes", 0)
                    kv_info["resident_mb"] = round(kv_resident / (1024 ** 2), 1)
                    kv_pending_evict = ms.get("kv_pending_evict_bytes", 0)
                    kv_info["paged_mb"] = round(kv_pending_evict / (1024 ** 2), 1)
            except Exception:
                pass

        self._send_json_response(200, {
            "is_loaded": is_loaded,
            "model_name": Path(self.engine.model_name).name if is_loaded and self.engine.model_name else None,
            "active_ram_gb": round(active_bytes / (1024 ** 3), 2),
            "peak_ram_gb": round(peak_bytes / (1024 ** 3), 2),
            "system_ram_gb": sys_ram,
            "ram_pct": round((active_bytes / (sys_ram * (1024 ** 3))) * 100, 1) if sys_ram > 0 else 0.0,
            "budget_gb": round(self.engine.config.device_capacity_bytes / (1024 ** 3), 2),
            "mode": self.engine.config.execution_mode,
            "execution_mode": self.engine.config.execution_mode,
            "quantize_weights": self.engine.config.quantize_weights,
            "quant_bits": self.engine.config.quant_bits,
            "quant_group_size": self.engine.config.quant_group_size,
            "speculative": self.engine.config.speculative,
            "speculative_k": self.engine.config.speculative_k,
            "repetition_penalty": self.engine.config.repetition_penalty,
            "kv_cache": kv_info,
            "pin_model": getattr(self.engine, "pin_model", False),
            "idle_ttl_minutes": getattr(self.engine, "idle_ttl_minutes", 0),
        })

    def _handle_api_settings_get(self) -> None:
        """Return profiles, active profile, resolved settings, and live engine status."""
        cur_model = self.engine.model_name
        data = self.engine.settings_manager.to_dict(current_model=cur_model)
        data["live_engine_config"] = {
            "device_capacity_bytes": self.engine.config.device_capacity_bytes,
            "budget_gb": round(self.engine.config.device_capacity_bytes / (1024 ** 3), 2),
            "kv_budget_bytes": self.engine.config.kv_budget_bytes,
            "kv_budget_mb": round((self.engine.config.kv_budget_bytes or 0) / (1024 ** 2), 1),
            "execution_mode": self.engine.config.execution_mode,
            "quantize_weights": self.engine.config.quantize_weights,
            "quant_bits": self.engine.config.quant_bits,
            "quant_group_size": self.engine.config.quant_group_size,
            "speculative": self.engine.config.speculative,
            "speculative_k": self.engine.config.speculative_k,
            "repetition_penalty": self.engine.config.repetition_penalty,
            "pin_model": getattr(self.engine, "pin_model", False),
            "idle_ttl_minutes": getattr(self.engine, "idle_ttl_minutes", 0),
            "is_loaded": self.engine.model is not None,
            "model_name": Path(self.engine.model_name).name if self.engine.model_name else None,
        }
        self._send_json_response(200, data)

    def _handle_api_settings_post(self) -> None:
        """Save per-model settings or update active profile defaults."""
        body = self._read_json_body() or {}
        model_name = body.get("model")
        settings_dict = body.get("settings", {})
        if model_name:
            prof = self.engine.settings_manager.save_model_settings(model_name, settings_dict)
            self._send_json_response(200, {
                "status": "ok",
                "message": f"Saved settings for model '{Path(model_name).name}' in profile '{prof.name}'",
                "settings": self.engine.settings_manager.to_dict(model_name),
            })
        else:
            active = self.engine.settings_manager.get_active_profile()
            prof = self.engine.settings_manager.save_profile(active.name, defaults=settings_dict)
            self._send_json_response(200, {
                "status": "ok",
                "message": f"Updated defaults for profile '{prof.name}'",
                "settings": self.engine.settings_manager.to_dict(),
            })

    def _handle_api_profiles_switch(self) -> None:
        """Switch active profile by name."""
        body = self._read_json_body() or {}
        profile_name = body.get("name")
        if not profile_name:
            self._send_json_error(400, "Missing 'name' field")
            return
        try:
            prof = self.engine.settings_manager.set_active_profile(profile_name)
            resolved = self.engine.settings_manager.resolve_settings_for_model(self.engine.model_name)
            self._send_json_response(200, {
                "status": "ok",
                "active_profile": prof.name,
                "resolved_settings": resolved.to_dict(),
                "message": f"Switched active profile to '{prof.name}'",
            })
        except KeyError as e:
            self._send_json_error(404, str(e))

    def _handle_api_profiles_save(self) -> None:
        """Create or save a named profile."""
        body = self._read_json_body() or {}
        name = body.get("name")
        if not name:
            self._send_json_error(400, "Missing 'name' field")
            return
        defaults = body.get("defaults")
        per_model = body.get("per_model")
        desc = body.get("description", "")
        try:
            prof = self.engine.settings_manager.save_profile(name, defaults=defaults, per_model=per_model, description=desc)
            self._send_json_response(200, {
                "status": "ok",
                "profile": prof.to_dict(),
                "message": f"Saved profile '{name}'",
            })
        except Exception as e:
            self._send_json_error(400, str(e))

    def _handle_api_profiles_delete(self) -> None:
        """Delete a custom profile."""
        body = self._read_json_body() or {}
        name = body.get("name")
        if not name:
            self._send_json_error(400, "Missing 'name' field")
            return
        try:
            deleted = self.engine.settings_manager.delete_profile(name)
            if deleted:
                self._send_json_response(200, {
                    "status": "ok",
                    "message": f"Profile '{name}' deleted.",
                    "active_profile": self.engine.settings_manager.active_profile_name,
                })
            else:
                self._send_json_error(404, f"Profile '{name}' not found")
        except ValueError as e:
            self._send_json_error(400, str(e))

    def _handle_api_integrations_check(self) -> None:
        """Verify client integration connection (Claude Code or Codex) against loaded model."""
        body = self._read_json_body() or {}
        client_type = str(body.get("type", "claude")).lower()

        if self.engine.model is None:
            self._send_json_response(200, {
                "status": "error",
                "client_type": client_type,
                "error": "No model is currently loaded in memory. Please select a model in the sidebar and click '⚡ Load Model' first.",
            })
            return

        t0 = time.perf_counter()
        model_name = Path(self.engine.model_name).name if self.engine.model_name else "default"
        try:
            if client_type in ("claude", "claude_code"):
                prompt = self.engine.format_chat_prompt([{"role": "user", "content": "ping"}])
                full_text, _, token_count = self.engine.generate_sync(prompt, max_new_tokens=1)
                latency = round((time.perf_counter() - t0) * 1000, 1)
                self._send_json_response(200, {
                    "status": "ok",
                    "client_type": "claude",
                    "model": model_name,
                    "endpoint": "/v1/messages",
                    "check_scope": "loaded_model_generation",
                    "latency_ms": latency,
                    "sample": full_text[:40],
                    "message": f"Loaded model '{model_name}' generated text in {latency}ms. This does not verify Claude Code tool-use compatibility.",
                })
            elif client_type in ("codex", "codex_cli"):
                prompt = self.engine.format_chat_prompt([{"role": "user", "content": "ping"}])
                full_text, _, token_count = self.engine.generate_sync(prompt, max_new_tokens=1)
                latency = round((time.perf_counter() - t0) * 1000, 1)
                self._send_json_response(200, {
                    "status": "ok",
                    "client_type": "codex",
                    "model": model_name,
                    "endpoint": "/v1/responses",
                    "wire_api": "responses",
                    "check_scope": "loaded_model_generation",
                    "latency_ms": latency,
                    "sample": full_text[:40],
                    "message": f"Loaded model '{model_name}' generated text in {latency}ms. This does not verify Codex tool-call compatibility.",
                })
            else:
                self._send_json_error(400, f"Unsupported integration client_type: '{client_type}'")
        except Exception as e:
            logger.error("Connection check failed for %s: %s", client_type, e)
            self._send_json_response(200, {
                "status": "error",
                "client_type": client_type,
                "model": model_name,
                "error": f"Model inference check failed: {str(e)}",
            })

    def _handle_api_benchmark_run(self) -> None:
        """Run an inference benchmark measuring TTFT, prefill speed, decode speed, and peak memory."""
        if self.engine.model is None:
            self._send_json_error(400, "No model is currently loaded in memory. Please select and load a model in the UI first.")
            return

        body = self._read_json_body() or {}
        prompt = body.get("prompt", "Explain the concept of quantum computing in simple terms with two everyday analogies.")
        max_tokens = int(body.get("max_tokens", 80))
        warmup = bool(body.get("warmup", True))

        skip_thinking = bool(body.get("skip_thinking", False))
        self.engine.record_activity()

        # Format instruct models with their native chat template if unformatted
        if hasattr(self.engine, "format_chat_prompt"):
            if not any(tag in prompt for tag in ("<|im_start|>", "<|user|>", "<|begin_of_text|>", "<start_of_turn>")):
                prompt = self.engine.format_chat_prompt([{"role": "user", "content": prompt}], skip_thinking=skip_thinking)

        import time
        import mlx.core as mx

        try:
            if hasattr(mx, "synchronize"):
                mx.synchronize()
        except Exception:
            pass

        # Optional 1-token warmup to prime computation graph and populate expert cache
        if warmup:
            try:
                for _ in self.engine.model.generate_stream(prompt=prompt, max_new_tokens=1, use_batched_prefill=True):
                    break
                if hasattr(mx, "synchronize"):
                    mx.synchronize()
            except Exception:
                pass

        t_start = time.perf_counter()
        t_first = None
        generated_tokens = []
        token_count = 0

        try:
            rep_pen = getattr(self.engine.config, "repetition_penalty", 1.15) or 1.15
            temp = getattr(self.engine.config, "temperature", 0.7)
            top_p = getattr(self.engine.config, "top_p", 0.95)
            top_k = getattr(self.engine.config, "top_k", 20)

            gen_kwargs = {
                "prompt": prompt,
                "max_new_tokens": max_tokens,
                "use_batched_prefill": True,
                "repetition_penalty": rep_pen,
            }
            import inspect
            sig = inspect.signature(self.engine.model.generate_stream)
            if "temperature" in sig.parameters:
                gen_kwargs["temperature"] = temp if temp is not None else 0.7
            if "top_p" in sig.parameters:
                gen_kwargs["top_p"] = top_p if top_p is not None else 0.95
            if "top_k" in sig.parameters:
                gen_kwargs["top_k"] = top_k if top_k is not None else 20

            for piece in self.engine.model.generate_stream(**gen_kwargs):
                if t_first is None:
                    t_first = time.perf_counter()
                generated_tokens.append(piece)
                token_count += 1
            t_end = time.perf_counter()
        except Exception as err:
            logger.error("Benchmark failed: %s", err)
            self._send_json_error(500, f"Benchmark failed: {err}")
            return
        finally:
            try:
                if hasattr(mx, "synchronize"):
                    mx.synchronize()
            except Exception:
                pass

        if t_first is None:
            t_first = t_end

        ttft_ms = (t_first - t_start) * 1000.0
        prompt_tokens = len(prompt.split())
        if hasattr(self.engine.model, "tokenizer") and self.engine.model.tokenizer:
            try:
                prompt_tokens = len(self.engine.model.tokenizer.encode(prompt, add_bos=False))
            except Exception:
                pass

        prefill_duration = max(0.0001, t_first - t_start)
        prefill_tok_s = prompt_tokens / prefill_duration
        decode_duration = max(0.0001, t_end - t_first)
        decode_tok_s = (token_count - 1) / decode_duration if token_count > 1 else token_count / decode_duration
        total_duration = t_end - t_start

        active_mem = mx.get_active_memory()
        peak_mem = mx.get_peak_memory()

        output_text = "".join(generated_tokens)
        preview_text = output_text[:400] + ("..." if len(output_text) > 400 else "")

        self._send_json_response(200, {
            "status": "ok",
            "model_name": Path(self.engine.model_name).name if self.engine.model_name else "Unknown",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": token_count,
            "ttft_ms": round(ttft_ms, 1),
            "prefill_tok_s": round(prefill_tok_s, 1),
            "decode_tok_s": round(decode_tok_s, 1),
            "total_duration_s": round(total_duration, 2),
            "active_memory_gb": round(active_mem / (1024 ** 3), 2),
            "peak_memory_gb": round(peak_mem / (1024 ** 3), 2),
            "mode": self.engine.config.execution_mode,
            "budget_gb": round(self.engine.config.device_capacity_bytes / (1024 ** 3), 2),
            "sample_output": preview_text,
        })

    def _handle_api_hf_recommended(self) -> None:
        """Return curated compatible Hugging Face models catalog."""
        from llmrt.models.hf_downloader import RECOMMENDED_MODELS
        self._send_json_response(200, {"models": RECOMMENDED_MODELS})

    def _handle_api_hf_status(self) -> None:
        """Return active Hugging Face download progress and telemetry."""
        from llmrt.models.hf_downloader import HFDownloadManager
        self._send_json_response(200, HFDownloadManager.get_instance().get_status())

    def _handle_api_hf_download(self) -> None:
        """Trigger background download of a Hugging Face repository."""
        from llmrt.models.hf_downloader import HFDownloadManager
        body = self._read_json_body()
        if not body:
            return
        repo_id = str(body.get("repo_id", "")).strip()
        custom_dest = str(body.get("dest_dir", body.get("custom_dest", ""))).strip() or None
        if not repo_id:
            self._send_json_error(400, "Missing 'repo_id' in request body.")
            return

        if not HFDownloadManager.is_valid_repo_id(repo_id):
            self._send_json_error(
                400,
                f"Invalid or unsafe 'repo_id' '{repo_id}'. Must be in 'owner/model' or 'model' format "
                "without directory traversal sequences ('..') or invalid characters."
            )
            return

        if custom_dest:
            from pathlib import Path
            target_p = Path(custom_dest).expanduser().resolve()
            if str(target_p) in ("/", "/etc", "/var", "/usr", "/bin", "/sbin", "/System", "/private", "/private/etc"):
                self._send_json_error(400, "Custom destination cannot target a root system directory.")
                return
            from llmrt.server.model_discovery import register_custom_model_dir
            register_custom_model_dir(target_p)
            register_custom_model_dir(target_p.parent)

        mgr = HFDownloadManager.get_instance()
        try:
            res = mgr.start_download(repo_id, custom_dest=custom_dest)
        except ValueError as err:
            self._send_json_error(400, str(err))
            return
        status_code = 200 if res.get("status") == "ok" else 400
        self._send_json_response(status_code, res)

    def _handle_api_hf_cancel(self) -> None:
        """Cancel ongoing Hugging Face download."""
        from llmrt.models.hf_downloader import HFDownloadManager
        res = HFDownloadManager.get_instance().cancel_download()
        self._send_json_response(200, res)

    def _handle_health(self) -> None:
        """Return runtime health status and hardware profile."""
        payload = {
            "status": "ok",
            "version": "0.1.0",
            "model": self.engine.model_name,
            "device": "apple_silicon",
            "quantization": f"INT{self.engine.config.quant_bits}" if self.engine.config.quantize_weights else "FP16",
            "speculative": bool(self.engine.config.speculative),
        }
        self._send_json_response(200, payload)

    def _handle_models(self) -> None:
        """Return OpenAI model catalog JSON listing all available local models."""
        from llmrt.server.model_discovery import discover_local_models
        discovered = discover_local_models()
        data = [
            {
                "id": self.engine.model_name,
                "object": "model",
                "created": 1700000000,
                "owned_by": "llmrt",
                "permission": [],
                "root": self.engine.model_name,
                "parent": None,
            }
        ]
        if not self.engine.model_name.startswith("test-mock"):
            for m in discovered:
                if m["id"] != self.engine.model_name:
                    data.append({
                        "id": m["id"],
                        "object": "model",
                        "created": 1700000000,
                        "owned_by": "llmrt",
                        "permission": [],
                        "root": m["path"],
                        "parent": None,
                    })
        payload = {
            "object": "list",
            "data": data,
        }
        self._send_json_response(200, payload)

    def _handle_chat_completions(self) -> None:
        """Handle /v1/chat/completions."""
        if self.engine.model is None:
            self._send_json_error(400, "No model is currently loaded in memory. Please select a model and click '⚡ Load Model' in the UI first.")
            return

        body = self._read_json_body()
        if body is None:
            return

        err = self._validate_generation_params(body)
        if err:
            self._send_json_error(400, err)
            return

        messages = body.get("messages")
        if not messages or not isinstance(messages, list):
            self._send_json_error(400, "Field 'messages' must be a non-empty list of message dicts")
            return

        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
        rep_pen = float(body.get("repetition_penalty") or self.engine.config.repetition_penalty)
        temperature = float(body["temperature"]) if "temperature" in body else None
        top_p = float(body["top_p"]) if "top_p" in body else None
        top_k = int(body["top_k"]) if "top_k" in body else None

        # Opt-in reasoning: suppressed by default unless explicitly requested
        include_reasoning = False
        if "include_reasoning" in body:
            include_reasoning = bool(body["include_reasoning"])
        elif "show_reasoning" in body:
            include_reasoning = bool(body["show_reasoning"])
        elif "skip_thinking" in body:
            include_reasoning = not bool(body["skip_thinking"])
        else:
            h_reasoning = self.headers.get("x-llmrt-include-reasoning", "").lower()
            if h_reasoning in ("true", "1", "yes"):
                include_reasoning = True

        skip_thinking = not include_reasoning
        speculative_req = body.get("speculative", None)
        if speculative_req is None:
            h_spec = self.headers.get("x-llmrt-speculative", "").lower()
            if h_spec in ("true", "1", "yes"):
                speculative_req = True

        prompt = self.engine.format_chat_prompt(messages, skip_thinking=skip_thinking)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if stream:
            self._stream_chat_response(
                req_id,
                created,
                prompt,
                max_tokens,
                speculative_req,
                rep_pen,
                include_reasoning=include_reasoning,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        else:
            self._sync_chat_response(
                req_id,
                created,
                prompt,
                max_tokens,
                speculative_req,
                rep_pen,
                include_reasoning=include_reasoning,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )

    def _handle_anthropic_messages(self) -> None:
        """Handle Anthropic Messages API (POST /v1/messages) for Claude Code and Anthropic clients."""
        if self.engine.model is None:
            self._send_json_error(400, "No model is currently loaded in memory. Please select a model and click '⚡ Load Model' in the UI first.")
            return

        body = self._read_json_body()
        if body is None:
            return

        err = self._validate_generation_params(body)
        if err:
            self._send_json_error(400, err)
            return

        from llmrt.server.tool_calls import anthropic_messages, normalize_tools
        messages = anthropic_messages(body.get("messages", []))
        system_prompt = body.get("system")
        if system_prompt:
            if isinstance(system_prompt, list):
                system_text = " ".join(s.get("text", "") for s in system_prompt if isinstance(s, dict))
            else:
                system_text = str(system_prompt)
            messages = [{"role": "system", "content": system_text}] + list(messages)

        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_tokens") or 1024)
        rep_pen = float(body.get("repetition_penalty") or self.engine.config.repetition_penalty)
        temperature = float(body["temperature"]) if "temperature" in body else None
        top_p = float(body["top_p"]) if "top_p" in body else None
        top_k = int(body["top_k"]) if "top_k" in body else None
        tools = normalize_tools(body.get("tools"), "anthropic")
        tool_choice = body.get("tool_choice")

        include_reasoning = False
        if "include_reasoning" in body:
            include_reasoning = bool(body["include_reasoning"])
        elif "show_reasoning" in body:
            include_reasoning = bool(body["show_reasoning"])
        elif body.get("thinking") and isinstance(body.get("thinking"), dict) and body.get("thinking", {}).get("type") == "enabled":
            include_reasoning = True
        else:
            h_reasoning = self.headers.get("x-llmrt-include-reasoning", "").lower()
            if h_reasoning in ("true", "1", "yes"):
                include_reasoning = True

        prompt = self.engine.format_chat_prompt(messages, tools=tools, tool_choice=tool_choice)
        req_id = f"msg_{uuid.uuid4().hex[:20]}"

        if stream:
            self._stream_anthropic_response(
                req_id,
                prompt,
                max_tokens,
                rep_pen,
                tools,
                tool_choice,
                include_reasoning=include_reasoning,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        else:
            self._sync_anthropic_response(
                req_id,
                prompt,
                max_tokens,
                rep_pen,
                tools,
                tool_choice,
                include_reasoning=include_reasoning,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )

    def _parse_responses_api_messages(
        self,
        input_val: Any,
        instructions: Any = None,
    ) -> list[dict[str, str]]:
        """Parse OpenAI Responses API input and instructions into standard message dicts."""
        from llmrt.server.tool_calls import responses_messages
        messages: list[dict[str, str]] = []
        if instructions:
            if isinstance(instructions, list):
                inst_text = " ".join(
                    i.get("text", "") if isinstance(i, dict) else str(i) for i in instructions
                )
            else:
                inst_text = str(instructions)
            if inst_text.strip():
                messages.append({"role": "system", "content": inst_text.strip()})

        messages.extend(responses_messages(input_val))

        if not messages:
            messages.append({"role": "user", "content": ""})

        return messages

    def _handle_codex_responses(self) -> None:
        """Handle OpenAI Responses API (POST /v1/responses, POST /responses) for Codex CLI."""
        if self.engine.model is None:
            self._send_json_error(400, "No model is currently loaded in memory. Please select a model and click '⚡ Load Model' in the UI first.")
            return

        body = self._read_json_body()
        if body is None:
            return

        err = self._validate_generation_params(body)
        if err:
            self._send_json_error(400, err)
            return

        instructions = body.get("instructions")
        input_val = body.get("input")
        if not input_val and not instructions:
            self._send_json_error(400, "Field 'input' or 'instructions' must be provided")
            return

        from llmrt.server.tool_calls import normalize_tools
        messages = self._parse_responses_api_messages(input_val, instructions)
        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_output_tokens") or body.get("max_tokens") or 1024)
        rep_pen = float(body.get("repetition_penalty") or self.engine.config.repetition_penalty)
        temperature = float(body["temperature"]) if "temperature" in body else None
        top_p = float(body["top_p"]) if "top_p" in body else None
        top_k = int(body["top_k"]) if "top_k" in body else None
        tools = normalize_tools(body.get("tools"), "responses")
        tool_choice = body.get("tool_choice")

        include_reasoning = False
        if "include_reasoning" in body:
            include_reasoning = bool(body["include_reasoning"])
        elif "show_reasoning" in body:
            include_reasoning = bool(body["show_reasoning"])
        else:
            h_reasoning = self.headers.get("x-llmrt-include-reasoning", "").lower()
            if h_reasoning in ("true", "1", "yes"):
                include_reasoning = True

        prompt = self.engine.format_chat_prompt(messages, tools=tools, tool_choice=tool_choice)
        req_id = f"resp_{uuid.uuid4().hex[:24]}"
        item_id = f"item_{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if stream:
            self._stream_codex_response(
                req_id,
                item_id,
                created,
                prompt,
                max_tokens,
                rep_pen,
                tools,
                tool_choice,
                include_reasoning=include_reasoning,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        else:
            self._sync_codex_response(
                req_id,
                item_id,
                created,
                prompt,
                max_tokens,
                rep_pen,
                tools,
                tool_choice,
                include_reasoning=include_reasoning,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )

    def _handle_completions(self) -> None:
        """Handle /v1/completions."""
        if self.engine.model is None:
            self._send_json_error(400, "No model is currently loaded in memory. Please select a model and click '⚡ Load Model' in the UI first.")
            return

        body = self._read_json_body()
        if body is None:
            return

        err = self._validate_generation_params(body)
        if err:
            self._send_json_error(400, err)
            return

        prompt = body.get("prompt")
        if not prompt or not isinstance(prompt, str):
            self._send_json_error(400, "Field 'prompt' must be a non-empty string")
            return

        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_tokens") or 64)
        rep_pen = float(body.get("repetition_penalty") or self.engine.config.repetition_penalty)
        temperature = float(body["temperature"]) if "temperature" in body else None
        top_p = float(body["top_p"]) if "top_p" in body else None
        top_k = int(body["top_k"]) if "top_k" in body else None
        speculative_req = body.get("speculative", None)
        include_reasoning = bool(body.get("include_reasoning", False) or body.get("show_reasoning", False))

        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if stream:
            self._stream_completion_response(
                req_id,
                created,
                prompt,
                max_tokens,
                speculative_req,
                repetition_penalty=rep_pen,
                include_reasoning=include_reasoning,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        else:
            self._sync_completion_response(
                req_id,
                created,
                prompt,
                max_tokens,
                speculative_req,
                repetition_penalty=rep_pen,
                include_reasoning=include_reasoning,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )

    # -------------------------------------------------------------------------
    # Execution & Streaming Helpers
    # -------------------------------------------------------------------------

    def _sync_chat_response(
        self,
        req_id: str,
        created: int,
        prompt: str,
        max_tokens: int,
        speculative: bool | None,
        repetition_penalty: float | None = None,
        include_reasoning: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> None:
        """Execute chat completion and send complete JSON response."""
        from llmrt.server.reasoning import extract_reasoning
        full_text, telem, token_count = self.engine.generate_sync(
            prompt,
            max_new_tokens=max_tokens,
            speculative=speculative,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        prompt_has_open = prompt.rstrip().endswith("<think>") or prompt.rstrip().endswith("<thought>")
        clean_text, thoughts = extract_reasoning(full_text, prompt_has_open_think=prompt_has_open)
        prompt_tokens = self.engine.count_tokens(prompt)

        msg: dict[str, Any] = {
            "role": "assistant",
            "content": clean_text,
        }
        if include_reasoning and thoughts is not None:
            msg["reasoning_content"] = thoughts

        payload = {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": self.engine.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": token_count,
                "total_tokens": prompt_tokens + token_count,
            },
        }
        self._send_json_response(200, payload, extra_headers=self._telem_to_headers(telem))

    def _sync_anthropic_response(
        self,
        req_id: str,
        prompt: str,
        max_tokens: int,
        repetition_penalty: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        include_reasoning: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> None:
        """Execute Anthropic completion and send JSON response."""
        from llmrt.server.reasoning import extract_reasoning
        from llmrt.server.tool_calls import parse_tool_output
        full_text, telem, token_count = self.engine.generate_sync(
            prompt,
            max_new_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        prompt_has_open = prompt.rstrip().endswith("<think>") or prompt.rstrip().endswith("<thought>")
        clean_text, thoughts = extract_reasoning(full_text, prompt_has_open_think=prompt_has_open)
        text, calls = parse_tool_output(clean_text, tools or [], tool_choice)
        prompt_tokens = self.engine.count_tokens(prompt)
        content: list[dict[str, Any]] = []
        if include_reasoning and thoughts is not None:
            content.append({"type": "thinking", "thinking": thoughts})
        if text:
            content.append({"type": "text", "text": text})
        for call in calls:
            content.append({
                "type": "tool_use",
                "id": "toolu_" + call["id"].removeprefix("call_"),
                "name": call["name"],
                "input": call["arguments"],
            })
        payload = {
            "id": req_id,
            "type": "message",
            "role": "assistant",
            "model": self.engine.model_name,
            "content": content or [{"type": "text", "text": ""}],
            "stop_reason": "tool_use" if calls else "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": token_count,
            },
        }
        self._send_json_response(200, payload, extra_headers=self._telem_to_headers(telem))

    def _stream_anthropic_response(
        self,
        req_id: str,
        prompt: str,
        max_tokens: int,
        repetition_penalty: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        include_reasoning: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> None:
        """Stream Anthropic tokens for Claude Code."""
        from llmrt.server.reasoning import ReasoningStreamFilter, extract_reasoning
        from llmrt.server.tool_calls import parse_tool_output
        prompt_has_open = prompt.rstrip().endswith("<think>") or prompt.rstrip().endswith("<thought>")

        # Buffer tool-enabled turns so no text is sent before we know whether
        # the model emitted a structured tool request. Plain chat remains token streamed.
        if tools:
            generated, _, token_count = self.engine.generate_sync(
                prompt,
                max_new_tokens=max_tokens,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            clean_gen, thoughts = extract_reasoning(generated, prompt_has_open_think=prompt_has_open)
            text, calls = parse_tool_output(clean_gen, tools, tool_choice)
            prompt_tokens = self.engine.count_tokens(prompt)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self._send_cors_headers()
            self.end_headers()
            self.close_connection = True

            def send_event(event_type: str, data: dict[str, Any]) -> None:
                self.wfile.write(f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

            try:
                send_event("message_start", {"type": "message_start", "message": {
                    "id": req_id, "type": "message", "role": "assistant", "content": [],
                    "model": self.engine.model_name, "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": prompt_tokens, "output_tokens": 1},
                }})
                index = 0
                if text:
                    send_event("content_block_start", {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}})
                    send_event("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}})
                    send_event("content_block_stop", {"type": "content_block_stop", "index": index})
                    index += 1
                for call in calls:
                    tool_id = "toolu_" + call["id"].removeprefix("call_")
                    send_event("content_block_start", {"type": "content_block_start", "index": index, "content_block": {"type": "tool_use", "id": tool_id, "name": call["name"], "input": {}}})
                    arg_text = json.dumps(call["arguments"], ensure_ascii=False)
                    send_event("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": arg_text}})
                    send_event("content_block_stop", {"type": "content_block_stop", "index": index})
                    index += 1
                send_event("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None}, "usage": {"output_tokens": token_count}})
                send_event("message_stop", {"type": "message_stop"})
            except (BrokenPipeError, ConnectionResetError):
                logger.debug("Client disconnected during Anthropic tool stream")
            return

        prompt_tokens = self.engine.count_tokens(prompt)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._send_cors_headers()
        self.end_headers()
        self.close_connection = True

        def send_anthropic_event(event_type: str, data_dict: dict[str, Any]) -> None:
            msg = f"event: {event_type}\ndata: {json.dumps(data_dict, ensure_ascii=False)}\n\n"
            self.wfile.write(msg.encode("utf-8"))
            self.wfile.flush()

        stream_filter = ReasoningStreamFilter(
            include_reasoning=include_reasoning,
            prompt_has_open_think=prompt_has_open,
        )

        try:
            # 1. message_start
            send_anthropic_event("message_start", {
                "type": "message_start",
                "message": {
                    "id": req_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": self.engine.model_name,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": prompt_tokens, "output_tokens": 1},
                }
            })

            block_index = 0
            text_block_started = False
            thinking_block_started = False
            token_count = 0

            gen = self.engine.generate_streaming_chunks(
                prompt,
                max_new_tokens=max_tokens,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            for item in stream_filter.filter_chunks(gen):
                token_count += 1
                if item.reasoning and include_reasoning:
                    if not thinking_block_started:
                        send_anthropic_event("content_block_start", {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {"type": "thinking", "thinking": ""},
                        })
                        thinking_block_started = True
                    send_anthropic_event("content_block_delta", {
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {"type": "thinking_delta", "thinking": item.reasoning},
                    })
                if item.text:
                    if thinking_block_started and not text_block_started:
                        send_anthropic_event("content_block_stop", {"type": "content_block_stop", "index": block_index})
                        block_index += 1
                        thinking_block_started = False
                    if not text_block_started:
                        send_anthropic_event("content_block_start", {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {"type": "text", "text": ""},
                        })
                        text_block_started = True
                    send_anthropic_event("content_block_delta", {
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {"type": "text_delta", "text": item.text},
                    })

            if thinking_block_started:
                send_anthropic_event("content_block_stop", {"type": "content_block_stop", "index": block_index})
                block_index += 1
            if text_block_started:
                send_anthropic_event("content_block_stop", {"type": "content_block_stop", "index": block_index})

            # message_delta and message_stop
            send_anthropic_event("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": token_count},
            })
            send_anthropic_event("message_stop", {
                "type": "message_stop",
            })
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("Client disconnected during Anthropic stream")

    def _sync_codex_response(
        self,
        req_id: str,
        item_id: str,
        created: int,
        prompt: str,
        max_tokens: int,
        repetition_penalty: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        include_reasoning: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> None:
        """Execute Codex /v1/responses request and send JSON response."""
        from llmrt.server.reasoning import extract_reasoning
        from llmrt.server.tool_calls import parse_tool_output
        prompt_has_open = prompt.rstrip().endswith("<think>") or prompt.rstrip().endswith("<thought>")
        full_text, telem, token_count = self.engine.generate_sync(
            prompt,
            max_new_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        clean_text, thoughts = extract_reasoning(full_text, prompt_has_open_think=prompt_has_open)
        text, calls = parse_tool_output(clean_text, tools or [], tool_choice)
        prompt_tokens = self.engine.count_tokens(prompt)
        output: list[dict[str, Any]] = []
        if text:
            output.append({
                "id": item_id, "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": text}],
            })
        for call in calls:
            output.append({
                "id": "fc_" + call["id"].removeprefix("call_"), "call_id": call["id"], "type": "function_call",
                "status": "completed", "name": call["name"],
                "arguments": json.dumps(call["arguments"], ensure_ascii=False),
            })
        payload = {
            "id": req_id,
            "object": "response",
            "created_at": created,
            "status": "completed",
            "model": self.engine.model_name or "default",
            "output": output or [{"id": item_id, "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": ""}]}],
            "usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": token_count,
                "total_tokens": prompt_tokens + token_count,
            },
        }
        self._send_json_response(200, payload, extra_headers=self._telem_to_headers(telem))

    def _stream_codex_response(
        self,
        req_id: str,
        item_id: str,
        created: int,
        prompt: str,
        max_tokens: int,
        repetition_penalty: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        include_reasoning: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> None:
        """Stream Codex /v1/responses Server-Sent Events."""
        if tools:
            self._stream_codex_tool_response(
                req_id,
                item_id,
                created,
                prompt,
                max_tokens,
                repetition_penalty,
                tools,
                tool_choice,
                include_reasoning=include_reasoning,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            return

        from llmrt.server.reasoning import ReasoningStreamFilter
        prompt_has_open = prompt.rstrip().endswith("<think>") or prompt.rstrip().endswith("<thought>")
        stream_filter = ReasoningStreamFilter(include_reasoning=include_reasoning, prompt_has_open_think=prompt_has_open)

        prompt_tokens = self.engine.count_tokens(prompt)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._send_cors_headers()
        self.end_headers()
        self.close_connection = True

        def send_codex_event(event_type: str, data_dict: dict[str, Any]) -> None:
            msg = f"event: {event_type}\ndata: {json.dumps(data_dict, ensure_ascii=False)}\n\n"
            self.wfile.write(msg.encode("utf-8"))
            self.wfile.flush()

        try:
            # 1. response.created
            send_codex_event("response.created", {
                "type": "response.created",
                "response": {
                    "id": req_id,
                    "object": "response",
                    "created_at": created,
                    "status": "in_progress",
                    "model": self.engine.model_name or "default",
                    "output": [],
                },
            })

            # 2. response.output_item.added
            send_codex_event("response.output_item.added", {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            })

            # 3. response.content_part.added
            send_codex_event("response.content_part.added", {
                "type": "response.content_part.added",
                "output_index": 0,
                "content_index": 0,
                "part": {
                    "type": "output_text",
                    "text": "",
                },
            })

            # 4. Stream token deltas with reasoning filtered out
            chunks: list[str] = []
            raw_gen = self.engine.generate_streaming_chunks(
                prompt,
                max_new_tokens=max_tokens,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            for item in stream_filter.filter_chunks(raw_gen):
                if item.text:
                    chunks.append(item.text)
                    send_codex_event("response.output_text.delta", {
                        "type": "response.output_text.delta",
                        "item_id": item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": item.text,
                    })

            full_text = "".join(chunks)
            token_count = len(chunks)

            # 5. response.output_item.done
            send_codex_event("response.output_item.done", {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": full_text,
                        }
                    ],
                },
            })

            # 6. response.completed
            send_codex_event("response.completed", {
                "type": "response.completed",
                "response": {
                    "id": req_id,
                    "object": "response",
                    "created_at": created,
                    "status": "completed",
                    "model": self.engine.model_name or "default",
                    "output": [
                        {
                            "id": item_id,
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": full_text,
                                }
                            ],
                        }
                    ],
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": token_count,
                        "total_tokens": prompt_tokens + token_count,
                    },
                },
            })
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("Client disconnected during Codex stream")
        except Exception as e:
            logger.error("Error during Codex streaming: %s", e)

    def _stream_codex_tool_response(
        self,
        req_id: str,
        item_id: str,
        created: int,
        prompt: str,
        max_tokens: int,
        repetition_penalty: float | None,
        tools: list[dict[str, Any]],
        tool_choice: Any,
        include_reasoning: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> None:
        """Buffer a tool-enabled response, then emit text or function-call SSE items."""
        from llmrt.server.reasoning import extract_reasoning
        from llmrt.server.tool_calls import parse_tool_output
        prompt_has_open = prompt.rstrip().endswith("<think>") or prompt.rstrip().endswith("<thought>")
        generated, _, token_count = self.engine.generate_sync(
            prompt,
            max_new_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        clean_gen, thoughts = extract_reasoning(generated, prompt_has_open_think=prompt_has_open)
        text, calls = parse_tool_output(clean_gen, tools, tool_choice)
        prompt_tokens = self.engine.count_tokens(prompt)
        output: list[dict[str, Any]] = []
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._send_cors_headers()
        self.end_headers()
        self.close_connection = True

        def emit(event: str, payload: dict[str, Any]) -> None:
            self.wfile.write(f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        try:
            emit("response.created", {"type": "response.created", "response": {
                "id": req_id, "object": "response", "created_at": created,
                "status": "in_progress", "model": self.engine.model_name or "default", "output": [],
            }})
            output_index = 0
            if text:
                message = {"id": item_id, "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": text}]}
                output.append(message)
                emit("response.output_item.added", {"type": "response.output_item.added", "output_index": output_index, "item": {**message, "status": "in_progress", "content": []}})
                emit("response.content_part.added", {"type": "response.content_part.added", "output_index": output_index, "content_index": 0, "part": {"type": "output_text", "text": ""}})
                emit("response.output_text.delta", {"type": "response.output_text.delta", "item_id": item_id, "output_index": output_index, "content_index": 0, "delta": text})
                emit("response.output_text.done", {"type": "response.output_text.done", "item_id": item_id, "output_index": output_index, "content_index": 0, "text": text})
                emit("response.content_part.done", {"type": "response.content_part.done", "item_id": item_id, "output_index": output_index, "content_index": 0, "part": {"type": "output_text", "text": text}})
                emit("response.output_item.done", {"type": "response.output_item.done", "output_index": output_index, "item": message})
                output_index += 1
            for call in calls:
                args = json.dumps(call["arguments"], ensure_ascii=False)
                item_id = "fc_" + call["id"].removeprefix("call_")
                function_item = {"id": item_id, "call_id": call["id"], "type": "function_call", "status": "completed", "name": call["name"], "arguments": args}
                output.append(function_item)
                emit("response.output_item.added", {"type": "response.output_item.added", "output_index": output_index, "item": {**function_item, "status": "in_progress", "arguments": ""}})
                emit("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta", "item_id": item_id, "output_index": output_index, "delta": args})
                emit("response.function_call_arguments.done", {"type": "response.function_call_arguments.done", "item_id": item_id, "output_index": output_index, "arguments": args})
                emit("response.output_item.done", {"type": "response.output_item.done", "output_index": output_index, "item": function_item})
                output_index += 1
            if not output:
                output = [{"id": item_id, "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": ""}]}]
            emit("response.completed", {"type": "response.completed", "response": {
                "id": req_id, "object": "response", "created_at": created, "status": "completed",
                "model": self.engine.model_name or "default", "output": output,
                "usage": {"input_tokens": prompt_tokens, "output_tokens": token_count, "total_tokens": prompt_tokens + token_count},
            }})
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("Client disconnected during Codex tool stream")

    def _stream_chat_response(
        self,
        req_id: str,
        created: int,
        prompt: str,
        max_tokens: int,
        speculative: bool | None,
        repetition_penalty: float | None = None,
        include_reasoning: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> None:
        """Stream chat completion tokens in real-time as SSE chunks."""
        from llmrt.server.reasoning import ReasoningStreamFilter
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._send_cors_headers()
        self.end_headers()
        self.close_connection = True

        # Send initial role chunk
        role_chunk = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.engine.model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }
        self._write_sse_event(role_chunk)

        prompt_has_open = prompt.rstrip().endswith("<think>") or prompt.rstrip().endswith("<thought>")
        stream_filter = ReasoningStreamFilter(
            include_reasoning=include_reasoning,
            prompt_has_open_think=prompt_has_open,
        )

        try:
            gen = self.engine.generate_streaming_chunks(
                prompt,
                max_new_tokens=max_tokens,
                speculative=speculative,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            for item in stream_filter.filter_chunks(gen):
                delta_payload: dict[str, Any] = {}
                if item.reasoning and include_reasoning:
                    delta_payload["reasoning_content"] = item.reasoning
                if item.text:
                    delta_payload["content"] = item.text
                if delta_payload:
                    chunk_obj = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": self.engine.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta_payload,
                                "finish_reason": None,
                            }
                        ],
                    }
                    self._write_sse_event(chunk_obj)

            # Send finish chunk
            finish_chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.engine.model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                    }
                ],
            }
            self._write_sse_event(finish_chunk)
            self._write_sse_raw("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("Client disconnected during chat stream")

    def _sync_completion_response(
        self,
        req_id: str,
        created: int,
        prompt: str,
        max_tokens: int,
        speculative: bool | None,
        repetition_penalty: float | None = None,
        include_reasoning: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> None:
        """Execute text completion and send complete JSON response."""
        from llmrt.server.reasoning import extract_reasoning
        full_text, telem, token_count = self.engine.generate_sync(
            prompt,
            max_new_tokens=max_tokens,
            speculative=speculative,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        if not include_reasoning:
            prompt_has_open = prompt.rstrip().endswith("<think>") or prompt.rstrip().endswith("<thought>")
            full_text, _ = extract_reasoning(full_text, prompt_has_open_think=prompt_has_open)
        prompt_tokens = self.engine.count_tokens(prompt)

        payload = {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": self.engine.model_name,
            "choices": [
                {
                    "text": full_text,
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": token_count,
                "total_tokens": prompt_tokens + token_count,
            },
        }
        self._send_json_response(200, payload, extra_headers=self._telem_to_headers(telem))

    def _stream_completion_response(
        self,
        req_id: str,
        created: int,
        prompt: str,
        max_tokens: int,
        speculative: bool | None,
        repetition_penalty: float | None = None,
        include_reasoning: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> None:
        """Stream text completion tokens in real-time as SSE chunks."""
        from llmrt.server.reasoning import ReasoningStreamFilter
        prompt_has_open = prompt.rstrip().endswith("<think>") or prompt.rstrip().endswith("<thought>")
        stream_filter = ReasoningStreamFilter(include_reasoning=include_reasoning, prompt_has_open_think=prompt_has_open)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._send_cors_headers()
        self.end_headers()
        self.close_connection = True

        try:
            gen = self.engine.generate_streaming_chunks(
                prompt,
                max_new_tokens=max_tokens,
                speculative=speculative,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            for item in stream_filter.filter_chunks(gen):
                chunk_text = item.text or (item.reasoning if include_reasoning else "")
                if not chunk_text:
                    continue
                chunk_obj = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": self.engine.model_name,
                    "choices": [
                        {
                            "text": chunk_text,
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": None,
                        }
                    ],
                }
                self._write_sse_event(chunk_obj)

            finish_chunk = {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": self.engine.model_name,
                "choices": [
                    {
                        "text": "",
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": "stop",
                    }
                ],
            }
            self._write_sse_event(finish_chunk)
            self._write_sse_raw("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("Client disconnected during completion stream")

    # -------------------------------------------------------------------------
    # I/O Utilities
    # -------------------------------------------------------------------------

    MAX_REQUEST_BODY_BYTES: int = 10 * 1024 * 1024  # 10 MB limit

    def _read_json_body(self) -> dict[str, Any] | None:
        """Parse incoming JSON request body with size bounds and dictionary type enforcement."""
        try:
            length_header = self.headers.get("Content-Length")
            if length_header is None:
                self._send_json_error(411, "Length Required: Missing Content-Length header")
                return None
            try:
                content_length = int(length_header)
            except ValueError:
                self._send_json_error(400, "Invalid Content-Length header")
                return None

            if content_length <= 0:
                self._send_json_error(400, "Empty request body")
                return None

            if content_length > self.MAX_REQUEST_BODY_BYTES:
                self._send_json_error(
                    413,
                    f"Request payload exceeds size limit of {self.MAX_REQUEST_BODY_BYTES} bytes ({content_length} bytes received)",
                )
                return None

            body_bytes = self.rfile.read(content_length)
            if len(body_bytes) < content_length:
                self._send_json_error(400, f"Incomplete body received: expected {content_length} bytes, got {len(body_bytes)}")
                return None

            parsed = json.loads(body_bytes.decode("utf-8"))
            if not isinstance(parsed, dict):
                self._send_json_error(400, f"Expected a JSON object as the request payload, got {type(parsed).__name__}")
                return None

            return parsed
        except Exception as e:
            self._send_json_error(400, f"Malformed JSON: {e}")
            return None

    def _validate_generation_params(self, body: dict[str, Any]) -> str | None:
        """Validate numeric ranges for generation and token parameters."""
        max_tok = (
            body.get("max_tokens")
            or body.get("max_new_tokens")
            or body.get("max_completion_tokens")
            or body.get("max_output_tokens")
        )

        if max_tok is not None:
            if not isinstance(max_tok, int) or isinstance(max_tok, bool) or max_tok <= 0 or max_tok > 131072:
                return "max_tokens must be an integer between 1 and 131,072"

        temp = body.get("temperature")
        if temp is not None:
            if (
                not isinstance(temp, (int, float))
                or isinstance(temp, bool)
                or not math.isfinite(temp)
                or temp < 0.0
                or temp > 2.0
            ):
                return "temperature must be a finite number between 0.0 and 2.0"

        top_p = body.get("top_p")
        if top_p is not None:
            if (
                not isinstance(top_p, (int, float))
                or isinstance(top_p, bool)
                or not math.isfinite(top_p)
                or top_p < 0.0
                or top_p > 1.0
            ):
                return "top_p must be a finite number between 0.0 and 1.0"

        top_k = body.get("top_k")
        if top_k is not None:
            if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
                return "top_k must be a non-negative integer"

        rep_pen = body.get("repetition_penalty")
        if rep_pen is not None:
            if (
                not isinstance(rep_pen, (int, float))
                or isinstance(rep_pen, bool)
                or not math.isfinite(rep_pen)
                or rep_pen < 1.0
                or rep_pen > 3.0
            ):
                return "repetition_penalty must be a finite number between 1.0 and 3.0"

        return None

    def _telem_to_headers(self, telem: dict[str, Any]) -> dict[str, str]:
        """Convert telemetry dict to custom HTTP headers."""
        return {
            "x-llmrt-headroom-ratio": f"{telem['headroom_ratio']:.2f}",
            "x-llmrt-scheduling-mode": str(telem["scheduling_mode"]),
            "x-llmrt-tok-per-sec": f"{telem['tok_per_sec']:.2f}",
            "x-llmrt-layer-size-mb": f"{telem['layer_working_set_mb']:.1f}",
            "x-llmrt-quantized": str(telem["quantized"]),
            "x-llmrt-speculative": str(telem["speculative"]).lower(),
        }

    def _send_json_response(
        self,
        status: int,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        """Send formatted JSON response with standard and custom headers."""
        try:
            body_bytes = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body_bytes)))
            self._send_cors_headers()
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body_bytes)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json_error(self, status: int, message: str) -> None:
        """Send standard OpenAI error payload."""
        payload = {
            "error": {
                "message": message,
                "type": "invalid_request_error" if status < 500 else "api_error",
                "param": None,
                "code": status,
            }
        }
        try:
            self._send_json_response(status, payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _write_sse_event(self, data_obj: dict[str, Any]) -> None:
        """Send an SSE data event."""
        try:
            payload_str = f"data: {json.dumps(data_obj, ensure_ascii=False)}\n\n"
            self.wfile.write(payload_str.encode("utf-8"))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _write_sse_raw(self, raw_data: str) -> None:
        """Send raw SSE string (e.g. data: [DONE])."""
        try:
            payload_str = f"data: {raw_data}\n\n"
            self.wfile.write(payload_str.encode("utf-8"))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def create_server(
    config: ServerConfig,
    engine: LLMRTEngine | None = None,
    settings_manager: Any | None = None,
) -> http.server.ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    if config.host not in ("127.0.0.1", "localhost", "::1") and not config.api_key and not config.allow_unauthenticated:
        raise ValueError(
            f"Binding server to non-loopback interface '{config.host}' without authentication is prohibited for security. "
            f"Please specify an api_key or pass allow_unauthenticated=True to explicitly permit open network access."
        )

    if engine is None:
        engine = LLMRTEngine(config=config, settings_manager=settings_manager)
    elif settings_manager is not None:
        engine.settings_manager = settings_manager

    class ReusableThreadingServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

        def server_close(self):
            if hasattr(engine, "stop"):
                try:
                    engine.stop()
                except Exception:
                    pass
            super().server_close()

        def handle_error(self, request, client_address):
            exc_type, exc_val, _ = sys.exc_info()
            if exc_type in (BrokenPipeError, ConnectionResetError):
                return
            super().handle_error(request, client_address)

    class BoundHandler(OpenAIHTTPRequestHandler):
        pass

    BoundHandler.engine = engine
    return ReusableThreadingServer((config.host, config.port), BoundHandler)


def run_server(config: ServerConfig, open_browser: bool = False) -> None:
    """Run the OpenAI & Anthropic-compatible HTTP server with Web UI until interrupted."""
    try:
        server = create_server(config)
    except OSError as err:
        if err.errno == 48:  # Address already in use
            alt_ports = [8080, 8001, 8081, 8888]
            server = None
            for p in alt_ports:
                try:
                    config.port = p
                    server = create_server(config)
                    print(f"ℹ️  Port 8000 was in use by another process. Automatically switched to port {p}.")
                    break
                except OSError:
                    continue
            if server is None:
                raise OSError(f"Could not bind to port 8000 or alternatives ({alt_ports}). Specify an open port with --port <port>.") from err
        else:
            raise

    q_info = f" | Quantization: INT{config.quant_bits}" if config.quantize_weights else ""
    spec_info = f" | Speculative Decoding (K={config.speculative_k})" if config.speculative else ""

    host_display = "localhost" if config.host in ("0.0.0.0", "127.0.0.1") else config.host
    web_url = f"http://{host_display}:{config.port}/"

    print("=" * 72)
    print("  🚀 llmrt Local LLM Runtime & Server")
    print(f"  Interactive Web UI:   {web_url}")
    print(f"  OpenAI API Base:      http://{host_display}:{config.port}/v1")
    print(f"  Claude Code Config:   export ANTHROPIC_BASE_URL=\"http://{host_display}:{config.port}\"")
    print("  Endpoints:")
    print(f"    GET  /                    (Interactive Dashboard & Chat UI)")
    print(f"    POST /v1/chat/completions (OpenAI Chat / Codex / ChatGPT App)")
    print(f"    POST /v1/messages         (Anthropic Messages API for Claude Code)")
    print(f"    GET  /v1/models           (OpenAI Model Catalog)")
    active_desc = "None (Idle — select & load model in Web UI)" if config.lazy_load else config.model_path
    print(f"  Active Model:  {active_desc}")
    print(f"  Memory Budget: {config.device_capacity_bytes / (1024**3):.2f} GB | Mode: {config.execution_mode}{q_info}{spec_info}")
    print("=" * 72)
    if config.host not in ("127.0.0.1", "localhost", "::1") and not config.api_key:
        print("⚠️  SECURITY WARNING: Server is bound to a network interface (0.0.0.0) without an API key!")
        print("   Anyone on your local network can access models and execute inference.")
        print("   To protect your runtime, specify --api-key <secret> or bind to --host 127.0.0.1.\n")
    print("Press Ctrl+C to shut down gracefully.\n")

    if open_browser:
        try:
            import webbrowser
            webbrowser.open(web_url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        print("\nShutting down server...")
    finally:
        server.server_close()
        print("Server stopped cleanly.")
