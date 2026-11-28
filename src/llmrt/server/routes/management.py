"""Management routes mixin for model lifecycle, settings, profiles, HF downloads, and telemetry."""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from llmrt.server.handler import OpenAIHTTPRequestHandler


class ManagementRoutesMixin:
    """Route mixin handling /api/models, /api/settings, /api/profiles, /api/telemetry, /api/benchmark, /api/hf."""

    def _handle_api_models(self: OpenAIHTTPRequestHandler) -> None:
        """Return discovered local models and currently active model status."""
        from llmrt.server.model_discovery import discover_local_models

        models = discover_local_models()
        is_loaded = self.engine.model is not None
        context_window = None
        if is_loaded:
            context_window = getattr(self.engine.model, "effective_context_tokens", None)
            if context_window is None:
                context_window = getattr(self.engine.model, "max_seq_len", None)
            if not isinstance(context_window, int) or isinstance(context_window, bool) or context_window <= 0:
                context_window = None
        payload = {
            "models": models,
            "active": self.engine.model_name if is_loaded else None,
            "is_loaded": is_loaded,
            "current_model": {
                "name": Path(self.engine.model_name).name if is_loaded and self.engine.model_name else None,
                "path": str(Path(self.engine.model_name).resolve()) if is_loaded and self.engine.model_name else None,
                "context_window": context_window,
                "budget_gb": round(self.engine.config.device_capacity_bytes / (1024**3), 2),
                "kv_budget_mb": round((self.engine.config.kv_budget_bytes or 0) / (1024**2), 1),
                "mode": self.engine.config.execution_mode,
                "execution_mode": self.engine.config.execution_mode,
                "quantize_weights": self.engine.config.quantize_weights,
                "quant_bits": self.engine.config.quant_bits,
                "quant_group_size": self.engine.config.quant_group_size,
                "quantize_kv": getattr(self.engine.config, "quantize_kv", False),
                "kv_quant_bits": getattr(self.engine.config, "kv_quant_bits", 8),
                "kv_quant_group_size": getattr(self.engine.config, "kv_quant_group_size", 32),
                "speculative": self.engine.config.speculative,
                "speculative_k": self.engine.config.speculative_k,
                "repetition_penalty": self.engine.config.repetition_penalty,
                "pin_model": getattr(self.engine, "pin_model", False),
                "idle_ttl_minutes": getattr(self.engine, "idle_ttl_minutes", 0),
                "is_loaded": is_loaded,
            },
        }
        self._send_json_response(200, payload)

    def _handle_api_load_model(self: OpenAIHTTPRequestHandler) -> None:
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
                f"Cannot load GGUF model '{p.name}': GGUF binary format (.gguf) is not supported by the Safetensors MLX engine. Please select a Safetensors or MLX-quantized model.",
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
                                f"Cannot load model '{p.name}': Model uses unsupported hybrid Linear Attention.",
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
            kv_quant_bits = int(body.get("kv_quant_bits", getattr(resolved, "kv_quant_bits", 8)))
            if kv_quant_bits not in (4, 8):
                self._send_json_error(400, "kv_quant_bits must be either 4 or 8")
                return
            kv_quant_group_size = int(body.get("kv_quant_group_size", getattr(resolved, "kv_quant_group_size", 32)))
            if kv_quant_group_size not in (32, 64, 128):
                self._send_json_error(400, "kv_quant_group_size must be 32, 64, or 128")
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
        quantize_kv = bool(body.get("quantize_kv", getattr(resolved, "quantize_kv", False)))
        speculative = bool(body.get("speculative", resolved.speculative))
        show_reasoning = bool(body.get("show_reasoning", getattr(resolved, "show_reasoning", False)))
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
            quantize_kv=quantize_kv,
            kv_quant_bits=kv_quant_bits,
            kv_quant_group_size=kv_quant_group_size,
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
                self.engine.settings_manager.save_model_settings(
                    model_path,
                    {
                        "budget_gb": budget_gb,
                        "kv_budget_mb": kv_budget_mb,
                        "execution_mode": mode,
                        "quantize_weights": quantize_weights,
                        "quant_bits": quant_bits,
                        "quant_group_size": quant_group_size,
                        "quantize_kv": quantize_kv,
                        "kv_quant_bits": kv_quant_bits,
                        "kv_quant_group_size": kv_quant_group_size,
                        "speculative": speculative,
                        "speculative_k": speculative_k,
                        "show_reasoning": show_reasoning,
                        "repetition_penalty": rep_pen,
                        "pin_model": pin_model,
                        "idle_ttl_minutes": idle_ttl_minutes,
                    },
                )

            self._send_json_response(
                200,
                {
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
                    "quantize_kv": quantize_kv,
                    "kv_quant_bits": kv_quant_bits,
                    "kv_quant_group_size": kv_quant_group_size,
                    "speculative": speculative,
                    "speculative_k": speculative_k,
                    "show_reasoning": show_reasoning,
                    "repetition_penalty": rep_pen,
                    "pin_model": pin_model,
                    "idle_ttl_minutes": idle_ttl_minutes,
                },
            )
        except Exception as e:
            logger.error("Failed to load model %s: %s", model_path, e)
            self._send_json_error(500, f"Failed to load model: {e}")

    def _handle_api_unload_model(self: OpenAIHTTPRequestHandler) -> None:
        """Evict model from memory and release all Metal/GPU RAM."""
        try:
            self.engine.unload_model()
            self._send_json_response(
                200,
                {
                    "status": "ok",
                    "message": "Model unloaded. GPU & Mac RAM completely freed.",
                    "is_loaded": False,
                },
            )
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            logger.error("Failed to unload model: %s", e)
            try:
                self._send_json_error(500, f"Failed to unload model: {e}")
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _handle_api_telemetry(self: OpenAIHTTPRequestHandler) -> None:
        """Return live telemetry on active model, RAM, KV cache residency, and Apple Silicon GPU."""
        import mlx.core as mx

        from llmrt.server.web_ui import get_system_ram_gb

        self.engine.check_idle_ttl()

        is_loaded = self.engine.model is not None
        active_bytes = mx.get_active_memory()
        peak_bytes = mx.get_peak_memory()
        sys_ram = get_system_ram_gb()

        kv_info = {
            "budget_mb": (self.engine.config.kv_budget_bytes or 0) / (1024**2),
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
                    kv_info["resident_mb"] = round(kv_resident / (1024**2), 1)
                    kv_pending_evict = ms.get("kv_pending_evict_bytes", 0)
                    kv_info["paged_mb"] = round(kv_pending_evict / (1024**2), 1)
            except Exception:
                pass

        self._send_json_response(
            200,
            {
                "is_loaded": is_loaded,
                "model_name": Path(self.engine.model_name).name if is_loaded and self.engine.model_name else None,
                "active_ram_gb": round(active_bytes / (1024**3), 2),
                "peak_ram_gb": round(peak_bytes / (1024**3), 2),
                "system_ram_gb": sys_ram,
                "ram_pct": round((active_bytes / (sys_ram * (1024**3))) * 100, 1) if sys_ram > 0 else 0.0,
                "budget_gb": round(self.engine.config.device_capacity_bytes / (1024**3), 2),
                "mode": self.engine.config.execution_mode,
                "execution_mode": self.engine.config.execution_mode,
                "quantize_weights": self.engine.config.quantize_weights,
                "quant_bits": self.engine.config.quant_bits,
                "quant_group_size": self.engine.config.quant_group_size,
                "quantize_kv": getattr(self.engine.config, "quantize_kv", False),
                "kv_quant_bits": getattr(self.engine.config, "kv_quant_bits", 8),
                "kv_quant_group_size": getattr(self.engine.config, "kv_quant_group_size", 32),
                "speculative": self.engine.config.speculative,
                "speculative_k": self.engine.config.speculative_k,
                "repetition_penalty": self.engine.config.repetition_penalty,
                "kv_cache": kv_info,
                "pin_model": getattr(self.engine, "pin_model", False),
                "idle_ttl_minutes": getattr(self.engine, "idle_ttl_minutes", 0),
            },
        )

    def _handle_api_settings_get(self: OpenAIHTTPRequestHandler) -> None:
        """Return profiles, active profile, resolved settings, and live engine status."""
        cur_model = self.engine.model_name
        data = self.engine.settings_manager.to_dict(current_model=cur_model)
        data["live_engine_config"] = {
            "device_capacity_bytes": self.engine.config.device_capacity_bytes,
            "budget_gb": round(self.engine.config.device_capacity_bytes / (1024**3), 2),
            "kv_budget_bytes": self.engine.config.kv_budget_bytes,
            "kv_budget_mb": round((self.engine.config.kv_budget_bytes or 0) / (1024**2), 1),
            "execution_mode": self.engine.config.execution_mode,
            "quantize_weights": self.engine.config.quantize_weights,
            "quant_bits": self.engine.config.quant_bits,
            "quant_group_size": self.engine.config.quant_group_size,
            "quantize_kv": getattr(self.engine.config, "quantize_kv", False),
            "kv_quant_bits": getattr(self.engine.config, "kv_quant_bits", 8),
            "kv_quant_group_size": getattr(self.engine.config, "kv_quant_group_size", 32),
            "speculative": self.engine.config.speculative,
            "speculative_k": self.engine.config.speculative_k,
            "repetition_penalty": self.engine.config.repetition_penalty,
            "pin_model": getattr(self.engine, "pin_model", False),
            "idle_ttl_minutes": getattr(self.engine, "idle_ttl_minutes", 0),
            "is_loaded": self.engine.model is not None,
            "model_name": Path(self.engine.model_name).name if self.engine.model_name else None,
        }
        self._send_json_response(200, data)

    def _handle_api_settings_post(self: OpenAIHTTPRequestHandler) -> None:
        """Save per-model settings or update active profile defaults."""
        body = self._read_json_body() or {}
        model_name = body.get("model")
        settings_dict = body.get("settings", {})
        if model_name:
            prof = self.engine.settings_manager.save_model_settings(model_name, settings_dict)
            self._send_json_response(
                200,
                {
                    "status": "ok",
                    "message": f"Saved settings for model '{Path(model_name).name}' in profile '{prof.name}'",
                    "settings": self.engine.settings_manager.to_dict(model_name),
                },
            )
        else:
            active = self.engine.settings_manager.get_active_profile()
            prof = self.engine.settings_manager.save_profile(active.name, defaults=settings_dict)
            self._send_json_response(
                200,
                {
                    "status": "ok",
                    "message": f"Updated defaults for profile '{prof.name}'",
                    "settings": self.engine.settings_manager.to_dict(),
                },
            )

    def _handle_api_profiles_switch(self: OpenAIHTTPRequestHandler) -> None:
        """Switch active profile by name."""
        body = self._read_json_body() or {}
        profile_name = body.get("name")
        if not profile_name:
            self._send_json_error(400, "Missing 'name' field")
            return
        try:
            prof = self.engine.settings_manager.set_active_profile(profile_name)
            resolved = self.engine.settings_manager.resolve_settings_for_model(self.engine.model_name)
            self._send_json_response(
                200,
                {
                    "status": "ok",
                    "active_profile": prof.name,
                    "resolved_settings": resolved.to_dict(),
                    "message": f"Switched active profile to '{prof.name}'",
                },
            )
        except KeyError as e:
            self._send_json_error(404, str(e))

    def _handle_api_profiles_save(self: OpenAIHTTPRequestHandler) -> None:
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
            self._send_json_response(
                200,
                {
                    "status": "ok",
                    "profile": prof.to_dict(),
                    "message": f"Saved profile '{name}'",
                },
            )
        except Exception as e:
            self._send_json_error(400, str(e))

    def _handle_api_profiles_delete(self: OpenAIHTTPRequestHandler) -> None:
        """Delete a custom profile."""
        body = self._read_json_body() or {}
        name = body.get("name")
        if not name:
            self._send_json_error(400, "Missing 'name' field")
            return
        try:
            deleted = self.engine.settings_manager.delete_profile(name)
            if deleted:
                self._send_json_response(
                    200,
                    {
                        "status": "ok",
                        "message": f"Profile '{name}' deleted.",
                        "active_profile": self.engine.settings_manager.active_profile_name,
                    },
                )
            else:
                self._send_json_error(404, f"Profile '{name}' not found")
        except ValueError as e:
            self._send_json_error(400, str(e))

    def _handle_api_integrations_check(self: OpenAIHTTPRequestHandler) -> None:
        """Verify client integration connection (Claude Code or Codex) against loaded model."""
        body = self._read_json_body() or {}
        client_type = str(body.get("type", "claude")).lower()

        if self.engine.model is None:
            self._send_json_response(
                200,
                {
                    "status": "error",
                    "client_type": client_type,
                    "error": "No model is currently loaded in memory. Please select a model in the sidebar and click '⚡ Load Model' first.",
                },
            )
            return

        t0 = time.perf_counter()
        model_name = Path(self.engine.model_name).name if self.engine.model_name else "default"
        try:
            if client_type in ("claude", "claude_code"):
                prompt = self.engine.format_chat_prompt([{"role": "user", "content": "ping"}])
                full_text, _, token_count = self.engine.generate_sync(prompt, max_new_tokens=1)
                latency = round((time.perf_counter() - t0) * 1000, 1)
                self._send_json_response(
                    200,
                    {
                        "status": "ok",
                        "client_type": "claude",
                        "model": model_name,
                        "endpoint": "/v1/messages",
                        "check_scope": "loaded_model_generation",
                        "latency_ms": latency,
                        "sample": full_text[:40],
                        "message": f"Loaded model '{model_name}' generated text in {latency}ms. This does not verify Claude Code tool-use compatibility.",
                    },
                )
            elif client_type in ("codex", "codex_cli"):
                prompt = self.engine.format_chat_prompt([{"role": "user", "content": "ping"}])
                full_text, _, token_count = self.engine.generate_sync(prompt, max_new_tokens=1)
                latency = round((time.perf_counter() - t0) * 1000, 1)
                self._send_json_response(
                    200,
                    {
                        "status": "ok",
                        "client_type": "codex",
                        "model": model_name,
                        "endpoint": "/v1/responses",
                        "wire_api": "responses",
                        "check_scope": "loaded_model_generation",
                        "latency_ms": latency,
                        "sample": full_text[:40],
                        "message": f"Loaded model '{model_name}' generated text in {latency}ms. This does not verify Codex tool-call compatibility.",
                    },
                )
            else:
                self._send_json_error(400, f"Unsupported integration client_type: '{client_type}'")
        except Exception as e:
            logger.error("Connection check failed for %s: %s", client_type, e)
            self._send_json_response(
                200,
                {
                    "status": "error",
                    "client_type": client_type,
                    "model": model_name,
                    "error": f"Model inference check failed: {str(e)}",
                },
            )

    def _handle_api_benchmark_run(self: OpenAIHTTPRequestHandler) -> None:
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

        self._send_json_response(
            200,
            {
                "status": "ok",
                "model_name": Path(self.engine.model_name).name if self.engine.model_name else "Unknown",
                "prompt_tokens": prompt_tokens,
                "completion_tokens": token_count,
                "ttft_ms": round(ttft_ms, 1),
                "prefill_tok_s": round(prefill_tok_s, 1),
                "decode_tok_s": round(decode_tok_s, 1),
                "total_duration_s": round(total_duration, 2),
                "active_memory_gb": round(active_mem / (1024**3), 2),
                "peak_memory_gb": round(peak_mem / (1024**3), 2),
                "mode": self.engine.config.execution_mode,
                "budget_gb": round(self.engine.config.device_capacity_bytes / (1024**3), 2),
                "sample_output": preview_text,
            },
        )

    def _handle_api_hf_recommended(self: OpenAIHTTPRequestHandler) -> None:
        """Return curated compatible Hugging Face models catalog."""
        from llmrt.models.hf_downloader import RECOMMENDED_MODELS

        self._send_json_response(200, {"models": RECOMMENDED_MODELS})

    def _handle_api_hf_status(self: OpenAIHTTPRequestHandler) -> None:
        """Return active Hugging Face download progress and telemetry."""
        from llmrt.models.hf_downloader import HFDownloadManager

        self._send_json_response(200, HFDownloadManager.get_instance().get_status())

    def _handle_api_hf_download(self: OpenAIHTTPRequestHandler) -> None:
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
                "without directory traversal sequences ('..') or invalid characters.",
            )
            return

        if custom_dest:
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

    def _handle_api_hf_cancel(self: OpenAIHTTPRequestHandler) -> None:
        """Cancel ongoing Hugging Face download."""
        from llmrt.models.hf_downloader import HFDownloadManager

        res = HFDownloadManager.get_instance().cancel_download()
        self._send_json_response(200, res)


__all__ = ["ManagementRoutesMixin"]
