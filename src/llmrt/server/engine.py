"""Execution engine wrapper for CausalLM models on Apple Silicon."""
from __future__ import annotations

import dataclasses
import gc
import inspect
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Generator, Sequence

from llmrt.execution.causal_lm import CausalLM
from llmrt.server.config import ServerConfig

logger = logging.getLogger(__name__)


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
        # Keep request model selection and generation together. The engine lock
        # protects generation itself; this lock prevents another request from
        # switching models between selection and generation.
        self.request_lock = threading.Lock()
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
                    quantize_kv=getattr(config, "quantize_kv", False),
                    kv_quant_bits=getattr(config, "kv_quant_bits", 8),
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
                    quantize_kv=getattr(config, "quantize_kv", False),
                    kv_quant_bits=getattr(config, "kv_quant_bits", 8),
                    kv_quant_group_size=getattr(config, "kv_quant_group_size", 32),
                )

    @staticmethod
    def _is_mlx_adapter_model(model_path: str | Path) -> bool:
        """Check if model uses hybrid linear attention or SSM requiring MLXModelAdapter."""
        p = Path(model_path)
        cfg_file = p / "config.json"
        if not cfg_file.exists():
            return False
        try:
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
                        quantize_kv=getattr(new_config, "quantize_kv", False),
                        kv_quant_bits=getattr(new_config, "kv_quant_bits", 8),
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
                        quantize_kv=getattr(new_config, "quantize_kv", False),
                        kv_quant_bits=getattr(new_config, "kv_quant_bits", 8),
                        kv_quant_group_size=getattr(new_config, "kv_quant_group_size", 32),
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
                                quantize_kv=getattr(old_config, "quantize_kv", False),
                                kv_quant_bits=getattr(old_config, "kv_quant_bits", 8),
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
                                quantize_kv=getattr(old_config, "quantize_kv", False),
                                kv_quant_bits=getattr(old_config, "kv_quant_bits", 8),
                                kv_quant_group_size=getattr(old_config, "kv_quant_group_size", 32),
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

        prefix_hit = getattr(self.model, "last_prefix_hit_tokens", 0) if self.model else 0
        prefix_prefilled = getattr(self.model, "last_prefix_prefilled_tokens", 0) if self.model else 0
        prefix_ratio = getattr(self.model, "last_prefix_hit_ratio", 0.0) if self.model else 0.0

        tok_rate = (tokens / elapsed) if elapsed > 0 else 0.0
        return {
            "headroom_ratio": headroom_ratio,
            "scheduling_mode": mode_str,
            "tok_per_sec": tok_rate,
            "layer_working_set_mb": layer_mb,
            "quantized": f"INT{self.config.quant_bits}" if self.config.quantize_weights else "FP16",
            "speculative": bool(self.config.speculative),
            "prefix_hit_tokens": prefix_hit,
            "prefix_prefilled_tokens": prefix_prefilled,
            "prefix_hit_ratio": prefix_ratio,
        }

    def get_prefix_telemetry_for_prompt(self, prompt: str) -> dict[str, Any]:
        """Inspect prefix match against loaded model prefix cache before generation."""
        if self.model is None or not hasattr(self.model, "prefix_cache") or self.model.prefix_cache is None:
            return {"prefix_hit_tokens": 0, "prefix_prefilled_tokens": 0, "prefix_hit_ratio": 0.0}
        tok = getattr(self.model, "tokenizer", None)
        if tok is None:
            return {"prefix_hit_tokens": 0, "prefix_prefilled_tokens": 0, "prefix_hit_ratio": 0.0}
        try:
            prompt_ids = tok.encode(prompt, add_bos=True)
            n_tokens = len(prompt_ids)
            if n_tokens == 0:
                return {"prefix_hit_tokens": 0, "prefix_prefilled_tokens": 0, "prefix_hit_ratio": 0.0}
            p = self.model.prefix_cache.match_prefix(prompt_ids)
            min_reuse = getattr(self.model.prefix_cache, "min_reuse_tokens", 16)
            if p >= min_reuse:
                capped_p = min(p, n_tokens - 1)
                return {
                    "prefix_hit_tokens": capped_p,
                    "prefix_prefilled_tokens": n_tokens - capped_p,
                    "prefix_hit_ratio": capped_p / n_tokens,
                }
            return {
                "prefix_hit_tokens": 0,
                "prefix_prefilled_tokens": n_tokens,
                "prefix_hit_ratio": 0.0,
            }
        except Exception:
            return {"prefix_hit_tokens": 0, "prefix_prefilled_tokens": 0, "prefix_hit_ratio": 0.0}

    def format_chat_prompt(
        self,
        messages: list[dict[str, str]],
        skip_thinking: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> str:
        """Format OpenAI chat messages into appropriate model prompt text."""
        model_tools: list[dict[str, Any]] = []
        if tools:
            model_tools = [{
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {"type": "object"}),
                },
            } for tool in tools]
        messages = [dict(message) for message in messages]

        # Prefer the model's tool-aware template. It owns both the tool schema
        # rendering and the expected call syntax, so don't mix in our fallback
        # JSON protocol when this path succeeds.
        has_chat_template = (
            self.model is not None
            and hasattr(self.model, "tokenizer")
            and getattr(self.model.tokenizer, "chat_template", None)
            and hasattr(self.model.tokenizer, "apply_chat_template")
        )
        if has_chat_template:
            try:
                template_messages = [dict(message) for message in messages]
                tool_instruction = ""
                if model_tools:
                    from llmrt.server.tool_calls import TOOL_FOLLOW_THROUGH_INSTRUCTION
                    tool_instruction = TOOL_FOLLOW_THROUGH_INSTRUCTION
                choice_type = tool_choice.get("type") if isinstance(tool_choice, dict) else tool_choice
                if model_tools and choice_type in ("required", "any"):
                    tool_instruction += " " + (
                        "You must call exactly one available tool using the call format specified by this model's template."
                    )
                elif model_tools and isinstance(tool_choice, dict):
                    function = tool_choice.get("function")
                    name = tool_choice.get("name") or (
                        function.get("name") if isinstance(function, dict) else None
                    )
                    if name:
                        tool_instruction += " " + (
                            f"You must call the tool named {name} using the call format specified by this model's template."
                        )
                if tool_instruction:
                    system = next((m for m in template_messages if m.get("role") == "system"), None)
                    if system is None:
                        template_messages.insert(0, {"role": "system", "content": tool_instruction})
                    else:
                        system["content"] = str(system.get("content", "")) + "\n\n" + tool_instruction
                template_kwargs = {"tokenize": False, "add_generation_prompt": True}
                if model_tools:
                    template_kwargs["tools"] = model_tools
                prompt = self.model.tokenizer.apply_chat_template(template_messages, **template_kwargs)
                if prompt:
                    m_lower = (self.model_name or "").lower()
                    if skip_thinking and any(k in m_lower for k in ("r1", "qwq", "reasoning")):
                        prompt += "<think>\n\n</think>\n\n"
                    return prompt
            except Exception as e:
                logger.debug("Tool-aware chat template failed, trying fallback: %s", e)

        if tools:
            from llmrt.server.tool_calls import tool_prompt
            tool_instruction = tool_prompt(tools, tool_choice)
            system = next((m for m in messages if m.get("role") == "system"), None)
            if system is None:
                messages.insert(0, {"role": "system", "content": tool_instruction})
            else:
                system["content"] = str(system.get("content", "")) + tool_instruction

        # If native tool rendering failed, retain the fallback instruction but
        # still use the tokenizer's regular chat formatting when available.
        if has_chat_template:
            try:
                prompt = self.model.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if prompt:
                    m_lower = (self.model_name or "").lower()
                    if skip_thinking and any(k in m_lower for k in ("r1", "qwq", "reasoning")):
                        prompt += "<think>\n\n</think>\n\n"
                    return prompt
            except Exception as e:
                logger.debug("Regular chat template failed, using manual fallback: %s", e)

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
        is_cancelled: Any | None = None,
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

            try:
                for chunk in gen:
                    if is_cancelled is not None and is_cancelled():
                        logger.info("Generation cancelled early by client disconnect or abort")
                        break
                    if not chunk:
                        continue
                    if any(eos_tag in chunk for eos_tag in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>")):
                        break
                    token_count += 1
                    yield chunk
            finally:
                if hasattr(gen, "close"):
                    try:
                        gen.close()
                    except Exception:
                        pass

            elapsed = time.perf_counter() - t0
            return self.get_telemetry(elapsed=elapsed, tokens=token_count)


__all__ = ["LLMRTEngine"]
