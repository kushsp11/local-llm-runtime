"""Integrations routes mixin for Claude Code (/v1/messages) and Codex CLI (/v1/responses)."""
from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from llmrt.server.handler import OpenAIHTTPRequestHandler


class IntegrationsRoutesMixin:
    """Route mixin handling Claude Code and Codex CLI integration endpoints."""

    def _handle_anthropic_messages(self: OpenAIHTTPRequestHandler) -> None:
        """Handle Anthropic Messages API (POST /v1/messages) for Claude Code and Anthropic clients."""
        body = self._read_json_body()
        if body is None:
            return
        if not self._ensure_model_loaded(body.get("model")):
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
        if tools and messages and messages[-1].get("role") == "user":
            last_text = str(messages[-1].get("content", "")).strip().lower().rstrip(".!")
            if last_text in {"yes", "continue", "go ahead", "ok", "proceed", "resume"}:
                messages[-1]["content"] = (
                    f"{messages[-1]['content']}\n\n"
                    "[System Reminder: Emit one valid JSON object per <tool_call>...</tool_call> tag "
                    "and include all required arguments such as 'file_path'.]"
                )

        include_reasoning = bool(
            getattr(self, "settings_manager", None)
            and self.settings_manager.get_effective_settings(self.engine.model_name).show_reasoning
        )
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
        self: OpenAIHTTPRequestHandler,
        input_val: Any,
        instructions: Any = None,
    ) -> list[dict[str, str]]:
        """Parse OpenAI Responses API input and instructions into standard message dicts."""
        from llmrt.server.tool_calls import responses_messages

        messages: list[dict[str, str]] = []
        if instructions:
            if isinstance(instructions, list):
                inst_text = " ".join(i.get("text", "") if isinstance(i, dict) else str(i) for i in instructions)
            else:
                inst_text = str(instructions)
            if inst_text.strip():
                messages.append({"role": "system", "content": inst_text.strip()})

        messages.extend(responses_messages(input_val))

        if not messages:
            messages.append({"role": "user", "content": ""})

        return messages

    def _handle_codex_responses(self: OpenAIHTTPRequestHandler) -> None:
        """Handle OpenAI Responses API (POST /v1/responses, POST /responses) for Codex CLI."""
        body = self._read_json_body()
        if body is None:
            return
        if not self._ensure_model_loaded(body.get("model")):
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

        include_reasoning = bool(
            getattr(self, "settings_manager", None)
            and self.settings_manager.get_effective_settings(self.engine.model_name).show_reasoning
        )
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

    def _sync_anthropic_response(
        self: OpenAIHTTPRequestHandler,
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
            "model": Path(self.engine.model_name).name if self.engine.model_name else "default",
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
        self: OpenAIHTTPRequestHandler,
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
            self._send_sse_headers(prompt=prompt)

            def send_event(event_type: str, data: dict[str, Any]) -> None:
                self.wfile.write(f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

            try:
                send_event(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": req_id,
                            "type": "message",
                            "role": "assistant",
                            "content": [],
                            "model": Path(self.engine.model_name).name if self.engine.model_name else "default",
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": prompt_tokens, "output_tokens": 1},
                        },
                    },
                )
                index = 0
                if text:
                    send_event(
                        "content_block_start",
                        {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
                    )
                    send_event(
                        "content_block_delta",
                        {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}},
                    )
                    send_event("content_block_stop", {"type": "content_block_stop", "index": index})
                    index += 1
                for call in calls:
                    tool_id = "toolu_" + call["id"].removeprefix("call_")
                    send_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": index,
                            "content_block": {"type": "tool_use", "id": tool_id, "name": call["name"], "input": {}},
                        },
                    )
                    arg_text = json.dumps(call["arguments"], ensure_ascii=False)
                    send_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {"type": "input_json_delta", "partial_json": arg_text},
                        },
                    )
                    send_event("content_block_stop", {"type": "content_block_stop", "index": index})
                    index += 1
                send_event(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None},
                        "usage": {"output_tokens": token_count},
                    },
                )
                send_event("message_stop", {"type": "message_stop"})
            except (BrokenPipeError, ConnectionResetError):
                logger.debug("Client disconnected during Anthropic tool stream")
            return

        prompt_tokens = self.engine.count_tokens(prompt)
        self._send_sse_headers(prompt=prompt)

        def send_anthropic_event(event_type: str, data_dict: dict[str, Any]) -> None:
            if not self.is_client_connected():
                raise BrokenPipeError("Client disconnected")
            msg = f"event: {event_type}\ndata: {json.dumps(data_dict, ensure_ascii=False)}\n\n"
            self.wfile.write(msg.encode("utf-8"))
            self.wfile.flush()

        stream_filter = ReasoningStreamFilter(
            include_reasoning=include_reasoning,
            prompt_has_open_think=prompt_has_open,
        )

        try:
            # 1. message_start
            send_anthropic_event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": req_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": Path(self.engine.model_name).name if self.engine.model_name else "default",
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": prompt_tokens, "output_tokens": 1},
                    },
                },
            )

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
                is_cancelled=lambda: not self.is_client_connected(),
            )
            for item in stream_filter.filter_chunks(gen):
                token_count += 1
                if item.reasoning and include_reasoning:
                    if not thinking_block_started:
                        send_anthropic_event(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": {"type": "thinking", "thinking": ""},
                            },
                        )
                        thinking_block_started = True
                    send_anthropic_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {"type": "thinking_delta", "thinking": item.reasoning},
                        },
                    )
                if item.text:
                    if thinking_block_started and not text_block_started:
                        send_anthropic_event("content_block_stop", {"type": "content_block_stop", "index": block_index})
                        block_index += 1
                        thinking_block_started = False
                    if not text_block_started:
                        send_anthropic_event(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )
                        text_block_started = True
                    send_anthropic_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {"type": "text_delta", "text": item.text},
                        },
                    )

            if thinking_block_started:
                send_anthropic_event("content_block_stop", {"type": "content_block_stop", "index": block_index})
                block_index += 1
            if text_block_started:
                send_anthropic_event("content_block_stop", {"type": "content_block_stop", "index": block_index})

            # message_delta and message_stop
            send_anthropic_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": token_count},
                },
            )
            send_anthropic_event(
                "message_stop",
                {
                    "type": "message_stop",
                },
            )
        except (BrokenPipeError, ConnectionResetError, OSError):
            logger.info("Client disconnected during Anthropic stream; generation aborted early.")

    def _sync_codex_response(
        self: OpenAIHTTPRequestHandler,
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
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text}],
            })
        for call in calls:
            output.append({
                "id": "fc_" + call["id"].removeprefix("call_"),
                "call_id": call["id"],
                "type": "function_call",
                "status": "completed",
                "name": call["name"],
                "arguments": json.dumps(call["arguments"], ensure_ascii=False),
            })
        payload = {
            "id": req_id,
            "object": "response",
            "created_at": created,
            "status": "completed",
            "model": self.engine.model_name or "default",
            "output": output
            or [
                {
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": ""}],
                }
            ],
            "usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": token_count,
                "total_tokens": prompt_tokens + token_count,
            },
        }
        self._send_json_response(200, payload, extra_headers=self._telem_to_headers(telem))

    def _stream_codex_response(
        self: OpenAIHTTPRequestHandler,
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
        self._send_sse_headers(prompt=prompt)

        def send_codex_event(event_type: str, data_dict: dict[str, Any]) -> None:
            if not self.is_client_connected():
                raise BrokenPipeError("Client disconnected")
            msg = f"event: {event_type}\ndata: {json.dumps(data_dict, ensure_ascii=False)}\n\n"
            self.wfile.write(msg.encode("utf-8"))
            self.wfile.flush()

        try:
            # 1. response.created
            send_codex_event(
                "response.created",
                {
                    "type": "response.created",
                    "response": {
                        "id": req_id,
                        "object": "response",
                        "created_at": created,
                        "status": "in_progress",
                        "model": self.engine.model_name or "default",
                        "output": [],
                    },
                },
            )

            # 2. response.output_item.added
            send_codex_event(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": [],
                    },
                },
            )

            # 3. response.content_part.added
            send_codex_event(
                "response.content_part.added",
                {
                    "type": "response.content_part.added",
                    "output_index": 0,
                    "content_index": 0,
                    "part": {
                        "type": "output_text",
                        "text": "",
                    },
                },
            )

            # 4. Stream token deltas with reasoning filtered out
            chunks: list[str] = []
            raw_gen = self.engine.generate_streaming_chunks(
                prompt,
                max_new_tokens=max_tokens,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                is_cancelled=lambda: not self.is_client_connected(),
            )
            for item in stream_filter.filter_chunks(raw_gen):
                if item.text:
                    chunks.append(item.text)
                    send_codex_event(
                        "response.output_text.delta",
                        {
                            "type": "response.output_text.delta",
                            "item_id": item_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": item.text,
                        },
                    )

            full_text = "".join(chunks)
            token_count = len(chunks)

            # 5. response.output_item.done
            send_codex_event(
                "response.output_item.done",
                {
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
                },
            )

            # 6. response.completed
            send_codex_event(
                "response.completed",
                {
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
                },
            )
        except (BrokenPipeError, ConnectionResetError, OSError):
            logger.info("Client disconnected during Codex stream; generation aborted early.")
        except Exception as e:
            logger.error("Error during Codex streaming: %s", e)

    def _stream_codex_tool_response(
        self: OpenAIHTTPRequestHandler,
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
        self._send_sse_headers(prompt=prompt)

        def emit(event: str, payload: dict[str, Any]) -> None:
            self.wfile.write(f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        try:
            emit(
                "response.created",
                {
                    "type": "response.created",
                    "response": {
                        "id": req_id,
                        "object": "response",
                        "created_at": created,
                        "status": "in_progress",
                        "model": self.engine.model_name or "default",
                        "output": [],
                    },
                },
            )
            output_index = 0
            if text:
                message = {
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text}],
                }
                output.append(message)
                emit(
                    "response.output_item.added",
                    {
                        "type": "response.output_item.added",
                        "output_index": output_index,
                        "item": {**message, "status": "in_progress", "content": []},
                    },
                )
                emit(
                    "response.content_part.added",
                    {
                        "type": "response.content_part.added",
                        "output_index": output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": ""},
                    },
                )
                emit(
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "delta": text,
                    },
                )
                emit(
                    "response.output_text.done",
                    {
                        "type": "response.output_text.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    },
                )
                emit(
                    "response.content_part.done",
                    {
                        "type": "response.content_part.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": text},
                    },
                )
                emit("response.output_item.done", {"type": "response.output_item.done", "output_index": output_index, "item": message})
                output_index += 1
            for call in calls:
                args = json.dumps(call["arguments"], ensure_ascii=False)
                item_id = "fc_" + call["id"].removeprefix("call_")
                function_item = {
                    "id": item_id,
                    "call_id": call["id"],
                    "type": "function_call",
                    "status": "completed",
                    "name": call["name"],
                    "arguments": args,
                }
                output.append(function_item)
                emit(
                    "response.output_item.added",
                    {
                        "type": "response.output_item.added",
                        "output_index": output_index,
                        "item": {**function_item, "status": "in_progress", "arguments": ""},
                    },
                )
                emit(
                    "response.function_call_arguments.delta",
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": args,
                    },
                )
                emit(
                    "response.function_call_arguments.done",
                    {
                        "type": "response.function_call_arguments.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "arguments": args,
                    },
                )
                emit(
                    "response.output_item.done",
                    {"type": "response.output_item.done", "output_index": output_index, "item": function_item},
                )
                output_index += 1
            if not output:
                output = [
                    {
                        "id": item_id,
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": ""}],
                    }
                ]
            emit(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        "id": req_id,
                        "object": "response",
                        "created_at": created,
                        "status": "completed",
                        "model": self.engine.model_name or "default",
                        "output": output,
                        "usage": {
                            "input_tokens": prompt_tokens,
                            "output_tokens": token_count,
                            "total_tokens": prompt_tokens + token_count,
                        },
                    },
                },
            )
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("Client disconnected during Codex tool stream")


__all__ = ["IntegrationsRoutesMixin"]
