"""Normalize client tool schemas and model-emitted calls for local agent APIs.

The server returns tool requests to the calling client. It never executes the
requested operation; Claude Code or Codex remains responsible for permissions
and execution in its own tool environment.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any


def normalize_tools(tools: Any, api: str) -> list[dict[str, Any]]:
    """Convert Anthropic or Responses API tool declarations to a common form."""
    result: list[dict[str, Any]] = []
    if not isinstance(tools, list):
        return result
    for raw in tools:
        if not isinstance(raw, dict):
            continue
        if api == "anthropic":
            name = raw.get("name")
            schema = raw.get("input_schema", {"type": "object", "properties": {}})
        else:
            if raw.get("type") != "function":
                continue
            fn = raw.get("function", raw)
            name = fn.get("name") if isinstance(fn, dict) else None
            schema = fn.get("parameters", {"type": "object", "properties": {}}) if isinstance(fn, dict) else {}
        if not isinstance(name, str) or not name:
            continue
        result.append({
            "name": name,
            "description": str(raw.get("description", "") or (raw.get("function", {}).get("description", "") if isinstance(raw.get("function"), dict) else "")),
            "input_schema": schema if isinstance(schema, dict) else {"type": "object"},
        })
    return result


def tool_prompt(tools: list[dict[str, Any]], choice: Any = None) -> str:
    """Build a deterministic text fallback for tokenizers without tool templates."""
    if not tools:
        return ""
    choice_text = "Use a tool only when useful."
    choice_type = choice.get("type") if isinstance(choice, dict) else choice
    if choice_type in ("required", "any"):
        choice_text = "You must call one of the available tools."
    elif isinstance(choice, dict):
        name = choice.get("name") or choice.get("function", {}).get("name")
        if name:
            choice_text = f"You must call the tool named {name}."
    rendered = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
    return (
        "\n\nAvailable tools (JSON schemas): " + rendered + "\n"
        + choice_text + " If you need a tool, respond only with this exact structure: "
        '<tool_call>{"name":"tool_name","arguments":{}}</tool_call>. '
        "Do not invent tool names or arguments. If no tool is needed, answer normally."
    )


def parse_tool_output(
    output: str,
    tools: list[dict[str, Any]],
    choice: Any = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract validated tagged JSON calls; preserve ordinary text verbatim."""
    if not tools:
        return output.strip(), []
    allowed = {tool["name"] for tool in tools}
    calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    pattern = re.compile(
        r"<tool_call>(.*?)</tool_call>"
        r"|<\|tool_call\|>(.*?)(?:<\|/tool_call\|>|$)"
        r"|\[TOOL_CALLS\]\s*(\[.*?\])"
        r"|<｜tool▁call▁begin｜>(.*?)<｜tool▁call▁end｜>",
        re.DOTALL,
    )
    for match in pattern.finditer(output):
        raw = next((g for g in match.groups() if g is not None), "").strip()
        # DeepSeek's native tool-call form places the function name before a
        # separator and JSON arguments after it.
        if "<｜tool▁sep｜>" in raw:
            name, raw_args = raw.split("<｜tool▁sep｜>", 1)
            try:
                parsed = {"name": name.strip(), "arguments": json.loads(raw_args.strip())}
            except json.JSONDecodeError:
                continue
        else:
            try:
                parsed = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                continue
        candidates = parsed if isinstance(parsed, list) else [parsed]
        parsed_calls: list[dict[str, Any]] = []
        for item in candidates:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("function", {}).get("name")
            args = item.get("arguments", item.get("input", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            required_name = None
            if isinstance(choice, dict) and choice.get("type") == "tool":
                required_name = choice.get("name")
            elif isinstance(choice, dict) and choice.get("type") == "function":
                required_name = choice.get("name")
            if name not in allowed or (required_name and name != required_name) or not isinstance(args, dict):
                continue
            parsed_calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "name": name, "arguments": args})
        if parsed_calls:
            calls.extend(parsed_calls)
            spans.append(match.span())

    if not calls:
        return output.strip(), []
    text = output
    for start, end in reversed(spans):
        text = text[:start] + text[end:]
    text = text.strip()
    if choice in ("required", "any") and not calls:
        return output.strip(), []
    return text, calls


def anthropic_messages(messages: Any) -> list[dict[str, str]]:
    """Flatten Anthropic text and tool-result blocks into replayable transcript text."""
    out: list[dict[str, str]] = []
    if not isinstance(messages, list):
        return out
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            pieces: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind == "text":
                    pieces.append(str(block.get("text", "")))
                elif kind == "tool_use":
                    pieces.append(f"[Assistant requested tool {block.get('name')} (id {block.get('id')}): {json.dumps(block.get('input', {}), ensure_ascii=False)}]")
                elif kind == "tool_result":
                    result = block.get("content", "")
                    if isinstance(result, list):
                        result = " ".join(str(p.get("text", "")) for p in result if isinstance(p, dict))
                    pieces.append(f"[Tool result for {block.get('tool_use_id')}: {result}]")
            text = "\n".join(pieces)
        else:
            text = str(content)
        out.append({"role": role, "content": text})
    return out


def responses_messages(input_items: Any) -> list[dict[str, str]]:
    """Flatten Responses API message and function-call replay items."""
    out: list[dict[str, str]] = []
    if isinstance(input_items, str):
        return [{"role": "user", "content": input_items}]
    if not isinstance(input_items, list):
        return out
    for item in input_items:
        if isinstance(item, str):
            out.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue
        kind = item.get("type", "message")
        if kind == "function_call":
            out.append({"role": "assistant", "content": f"[Assistant requested function {item.get('name')} (call_id {item.get('call_id')}): {item.get('arguments', '{}')}]"})
            continue
        if kind == "function_call_output":
            out.append({"role": "user", "content": f"[Function result for call_id {item.get('call_id')}: {item.get('output', '')}]"})
            continue
        role = str(item.get("role", "user"))
        content = item.get("content", "")
        if isinstance(content, list):
            parts = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") in ("input_text", "text", "output_text")]
            text = " ".join(filter(None, parts))
        else:
            text = str(content) if content is not None else ""
        out.append({"role": role, "content": text})
    return out
