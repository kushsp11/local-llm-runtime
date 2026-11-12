"""OpenAI-compatible routes mixin (/v1/chat/completions, /v1/completions, /v1/models, /health)."""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from llmrt.server.handler import OpenAIHTTPRequestHandler


class OpenAIRoutesMixin:
    """Route mixin handling standard OpenAI v1 and runtime health endpoints."""

    def _handle_health(self: OpenAIHTTPRequestHandler) -> None:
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

    def _handle_models(self: OpenAIHTTPRequestHandler) -> None:
        """Return OpenAI model catalog JSON listing all available local models."""
        from llmrt.server.model_discovery import discover_local_models

        discovered = discover_local_models()
        if self.engine.model_name and self.engine.model_name.startswith("test-mock"):
            discovered = []
        data = []
        seen: set[str] = set()
        for model in discovered:
            if not model.get("is_supported"):
                continue
            model_id = str(model.get("id") or Path(model["path"]).name)
            if model_id in seen:
                continue
            seen.add(model_id)
            data.append({
                "id": model_id,
                "object": "model",
                "created": 1700000000,
                "owned_by": "llmrt",
                "permission": [],
                "root": model["path"],
                "parent": None,
            })
        active_id = Path(self.engine.model_name).name if self.engine.model_name else None
        if active_id and active_id not in seen:
            data.insert(0, {
                "id": active_id,
                "object": "model",
                "created": 1700000000,
                "owned_by": "llmrt",
                "permission": [],
                "root": self.engine.model_name,
                "parent": None,
            })
        payload = {
            "object": "list",
            "data": data,
        }
        self._send_json_response(200, payload)

    def _handle_chat_completions(self: OpenAIHTTPRequestHandler) -> None:
        """Handle /v1/chat/completions."""
        body = self._read_json_body()
        if body is None:
            return
        if not self._ensure_model_loaded(body.get("model")):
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

    def _handle_completions(self: OpenAIHTTPRequestHandler) -> None:
        """Handle /v1/completions."""
        body = self._read_json_body()
        if body is None:
            return
        if not self._ensure_model_loaded(body.get("model")):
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

    def _sync_chat_response(
        self: OpenAIHTTPRequestHandler,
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

    def _stream_chat_response(
        self: OpenAIHTTPRequestHandler,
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

        self._send_sse_headers(prompt=prompt)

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
                is_cancelled=lambda: not self.is_client_connected(),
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
        except (BrokenPipeError, ConnectionResetError, OSError):
            logger.info("Client disconnected during chat stream; generation aborted early.")

    def _sync_completion_response(
        self: OpenAIHTTPRequestHandler,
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
        self: OpenAIHTTPRequestHandler,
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
        self._send_sse_headers(prompt=prompt)

        try:
            gen = self.engine.generate_streaming_chunks(
                prompt,
                max_new_tokens=max_tokens,
                speculative=speculative,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                is_cancelled=lambda: not self.is_client_connected(),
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
        except (BrokenPipeError, ConnectionResetError, OSError):
            logger.info("Client disconnected during completion stream; generation aborted early.")


__all__ = ["OpenAIRoutesMixin"]
