"""OpenAI and Anthropic-compatible HTTP request handler and dispatchers."""
from __future__ import annotations

import http.server
import json
import logging
import math
import urllib.parse
from typing import TYPE_CHECKING, Any

from llmrt.server.routes.integrations import IntegrationsRoutesMixin
from llmrt.server.routes.management import ManagementRoutesMixin
from llmrt.server.routes.openai import OpenAIRoutesMixin
from llmrt.server.routes.ui import UIRoutesMixin

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from llmrt.server.engine import LLMRTEngine


class OpenAIHTTPRequestHandler(
    OpenAIRoutesMixin,
    IntegrationsRoutesMixin,
    ManagementRoutesMixin,
    UIRoutesMixin,
    http.server.BaseHTTPRequestHandler,
):
    """HTTP Request Handler implementing OpenAI v1 API endpoints."""

    # Attached at server creation time
    engine: LLMRTEngine

    MAX_REQUEST_BODY_BYTES: int = 10 * 1024 * 1024  # 10 MB limit

    def _ensure_model_loaded(self, requested_model: Any = None) -> bool:
        """Load a requested catalog model, or auto-load the configured model."""
        from pathlib import Path
        from llmrt.server.model_discovery import discover_local_models

        requested = str(requested_model).strip() if requested_model is not None else ""
        if requested:
            matches = [
                model for model in discover_local_models()
                if model.get("is_supported") and requested in (model.get("id"), model.get("name"), model.get("repo_id"))
            ]
            paths = {str(Path(model["path"]).resolve()) for model in matches}
            current_path = str(Path(self.engine.model_name).resolve()) if self.engine.model_name else None
            req_lower = requested.lower()
            if current_path and (
                requested in (Path(current_path).name, current_path)
                or req_lower in (Path(current_path).name.lower(), current_path.lower())
                or req_lower in ("default", "local", "model")
            ):
                return self.engine.model is not None or self._ensure_model_loaded()
            if not paths:
                # If a model is already loaded and request specifies a generic/client default model, use active model
                if self.engine.model is not None:
                    return True
                self._send_json_error(404, f"Unknown or unsupported model '{requested}'. See GET /v1/models.")
                return False
            if len(paths) != 1:
                self._send_json_error(400, f"Model id '{requested}' is ambiguous; use a unique model id.")
                return False
            model_path = next(iter(paths))
            if self.engine.model is not None and current_path == model_path:
                return True
            import dataclasses
            resolved = self.engine.settings_manager.resolve_settings_for_model(model_path)
            config = dataclasses.replace(
                self.engine.config,
                model_path=model_path,
                device_capacity_bytes=int(resolved.budget_gb * 1024**3),
                kv_budget_bytes=int(resolved.kv_budget_mb * 1024**2) if resolved.kv_budget_mb > 0 else None,
                execution_mode=resolved.execution_mode,
                quantize_weights=resolved.quantize_weights,
                quant_bits=resolved.quant_bits,
                quant_group_size=resolved.quant_group_size,
                quantize_kv=getattr(resolved, "quantize_kv", False),
                kv_quant_bits=getattr(resolved, "kv_quant_bits", 8),
                kv_quant_group_size=getattr(resolved, "kv_quant_group_size", 32),
                speculative=resolved.speculative,
                speculative_k=resolved.speculative_k,
                repetition_penalty=resolved.repetition_penalty,
                lazy_load=False,
            )
            try:
                self.engine.switch_model(config)
                self.engine.pin_model = resolved.pin_model
                self.engine.idle_ttl_minutes = resolved.idle_ttl_minutes
                self.engine.record_activity()
                return True
            except Exception as e:
                logger.error("Failed to load requested model %s: %s", model_path, e)
                self._send_json_error(500, f"Failed to load requested model: {e}")
                return False

        if self.engine.model is not None:
            return True

        model_path = self.engine.config.model_path or self.engine.model_name
        if model_path and Path(model_path).exists():
            logger.info("Auto-loading default configured model for incoming request: %s", model_path)
            try:
                self.engine.switch_model(self.engine.config)
                return True
            except Exception as e:
                logger.error("Failed to auto-load configured model %s: %s", model_path, e)
                self._send_json_error(500, f"Failed to auto-load configured model: {e}")
                return False
        self._send_json_error(
            400,
            "No model is currently loaded in memory. Please select a model and click '⚡ Load Model' in the UI first.",
        )
        return False

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default HTTP server stderr spew; log at debug level."""
        logger.debug("%s - - [%s] %s", self.address_string(), self.log_date_time_string(), format % args)

    def _is_trusted_origin(self, origin: str) -> bool:
        """Check if an Origin header is a trusted local or allowed origin."""
        if not origin:
            return True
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
        return auth_header == expected or x_api_key == self.engine.config.api_key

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
        if parsed_path.startswith("/api/") or parsed_path.startswith("/v1/"):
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
                    self._send_json_error(
                        403,
                        "Remote network access to model management endpoints requires an api_key configured on the server.",
                    )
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
            with self.engine.request_lock:
                self._handle_chat_completions()
        elif parsed_path == "/v1/completions":
            with self.engine.request_lock:
                self._handle_completions()
        elif parsed_path in ("/v1/messages", "/messages"):
            with self.engine.request_lock:
                self._handle_anthropic_messages()
        elif parsed_path in ("/v1/responses", "/responses"):
            with self.engine.request_lock:
                self._handle_codex_responses()
        elif parsed_path == "/api/models/load":
            with self.engine.request_lock:
                self._handle_api_load_model()
        elif parsed_path == "/api/models/unload":
            with self.engine.request_lock:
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
            with self.engine.request_lock:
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
            if not isinstance(temp, (int, float)) or isinstance(temp, bool) or not math.isfinite(temp) or temp < 0.0 or temp > 2.0:
                return "temperature must be a finite number between 0.0 and 2.0"

        top_p = body.get("top_p")
        if top_p is not None:
            if not isinstance(top_p, (int, float)) or isinstance(top_p, bool) or not math.isfinite(top_p) or top_p < 0.0 or top_p > 1.0:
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
        headers: dict[str, str] = {}
        if "headroom_ratio" in telem:
            headers["x-llmrt-headroom-ratio"] = f"{telem['headroom_ratio']:.2f}"
        if "scheduling_mode" in telem:
            headers["x-llmrt-scheduling-mode"] = str(telem["scheduling_mode"])
        if "tok_per_sec" in telem:
            headers["x-llmrt-tok-per-sec"] = f"{telem['tok_per_sec']:.2f}"
        if "layer_working_set_mb" in telem:
            headers["x-llmrt-layer-size-mb"] = f"{telem['layer_working_set_mb']:.1f}"
        if "quantized" in telem:
            headers["x-llmrt-quantized"] = str(telem["quantized"])
        if "speculative" in telem:
            headers["x-llmrt-speculative"] = str(telem["speculative"]).lower()

        if "prefix_hit_tokens" in telem:
            hit = int(telem["prefix_hit_tokens"])
            prefilled = int(telem.get("prefix_prefilled_tokens", 0))
            ratio = float(telem.get("prefix_hit_ratio", 0.0))
            headers["x-llmrt-prefix-hit-tokens"] = str(hit)
            headers["x-llmrt-prefix-prefilled-tokens"] = str(prefilled)
            headers["x-llmrt-prefix-prefill-tokens"] = str(prefilled)
            headers["x-llmrt-prefix-hit-ratio"] = f"{ratio:.4f}"
        return headers

    def _send_sse_headers(self, prompt: str | None = None) -> None:
        """Send standard SSE headers with CORS and prefix telemetry headers if available."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._send_cors_headers()
        if prompt and hasattr(self, "engine") and hasattr(self.engine, "get_prefix_telemetry_for_prompt"):
            try:
                pfx_telem = self.engine.get_prefix_telemetry_for_prompt(prompt)
                for k, v in self._telem_to_headers(pfx_telem).items():
                    if k.startswith("x-llmrt-prefix-"):
                        self.send_header(k, v)
            except Exception as e:
                logger.debug("Failed to set prefix headers for SSE: %s", e)
        self.end_headers()
        self.close_connection = True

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

    def is_client_connected(self) -> bool:
        """Check if the client TCP connection is still alive and open."""
        try:
            sock = getattr(self, "connection", None)
            if sock is None:
                return False
            import select
            import socket
            r, _, x = select.select([sock], [], [sock], 0)
            if x:
                return False
            if r:
                peek = sock.recv(1, socket.MSG_PEEK)
                if len(peek) == 0:
                    return False
            return True
        except (socket.error, OSError, AttributeError):
            return False

    def _write_sse_event(self, data_obj: dict[str, Any]) -> None:
        """Send an SSE data event."""
        if not self.is_client_connected():
            raise BrokenPipeError("Client disconnected")
        payload_str = f"data: {json.dumps(data_obj, ensure_ascii=False)}\n\n"
        self.wfile.write(payload_str.encode("utf-8"))
        self.wfile.flush()

    def _write_sse_raw(self, raw_data: str) -> None:
        """Send raw SSE string (e.g. data: [DONE])."""
        if not self.is_client_connected():
            raise BrokenPipeError("Client disconnected")
        payload_str = f"data: {raw_data}\n\n"
        self.wfile.write(payload_str.encode("utf-8"))
        self.wfile.flush()


__all__ = ["OpenAIHTTPRequestHandler"]
