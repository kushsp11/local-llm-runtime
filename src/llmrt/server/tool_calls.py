"""Normalize client tool schemas and model-emitted calls for local agent APIs.

The server returns tool requests to the calling client. It never executes the
requested operation; Claude Code or Codex remains responsible for permissions
and execution in its own tool environment.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

logger = logging.getLogger(__name__)

TOOL_FOLLOW_THROUGH_INSTRUCTION = (
    "Use the supplied tools to carry out the user's task. If you say you will inspect, "
    "read, search, or run something, issue the corresponding tool call in this response "
    "instead of ending with a plan. Follow the exact tool names and argument keys in "
    "the supplied schemas. After receiving tool results, continue the task and give the "
    "requested answer when the work is complete."
)


def validate_json_schema(data: Any, schema: dict[str, Any], path: str = "") -> tuple[bool, str | None]:
    """Recursively validate arbitrary JSON data against a JSON Schema.

    Supports:
    - types: object, array, string, integer, number, boolean, null
    - objects: properties, required, additionalProperties (bool or schema)
    - arrays: items (schema), minItems, maxItems
    - strings: minLength, maxLength, pattern, enum
    - numbers: minimum, maximum, exclusiveMinimum, exclusiveMaximum
    - enums and nested structures
    """
    if not isinstance(schema, dict) or not schema:
        return True, None

    # 1. Type validation
    expected_type = schema.get("type")
    if expected_type:
        types = [expected_type] if isinstance(expected_type, str) else list(expected_type)
        type_matched = False
        for t in types:
            if t == "object" and isinstance(data, dict):
                type_matched = True
            elif t == "array" and isinstance(data, list):
                type_matched = True
            elif t == "string" and isinstance(data, str):
                type_matched = True
            elif t == "integer" and isinstance(data, int) and not isinstance(data, bool):
                type_matched = True
            elif t == "number" and isinstance(data, (int, float)) and not isinstance(data, bool):
                type_matched = True
            elif t == "boolean" and isinstance(data, bool):
                type_matched = True
            elif t == "null" and data is None:
                type_matched = True
        if not type_matched:
            name = path or "root"
            return False, f"Value at {name} expected type '{expected_type}', got {type(data).__name__}"

    # 2. Enum check
    if "enum" in schema and isinstance(schema["enum"], list):
        if data not in schema["enum"]:
            name = path or "root"
            return False, f"Value at {name} ({data!r}) is not in allowed enum {schema['enum']}"

    # 3. String constraints
    if isinstance(data, str):
        if "minLength" in schema and len(data) < schema["minLength"]:
            name = path or "root"
            return False, f"String at {name} shorter than minLength ({len(data)} < {schema['minLength']})"
        if "maxLength" in schema and len(data) > schema["maxLength"]:
            name = path or "root"
            return False, f"String at {name} longer than maxLength ({len(data)} > {schema['maxLength']})"
        if "pattern" in schema:
            try:
                if not re.search(schema["pattern"], data):
                    name = path or "root"
                    return False, f"String at {name} does not match pattern {schema['pattern']!r}"
            except re.error:
                pass

    # 4. Number constraints
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        if "minimum" in schema and data < schema["minimum"]:
            name = path or "root"
            return False, f"Number at {name} less than minimum ({data} < {schema['minimum']})"
        if "maximum" in schema and data > schema["maximum"]:
            name = path or "root"
            return False, f"Number at {name} greater than maximum ({data} > {schema['maximum']})"
        if "exclusiveMinimum" in schema and data <= schema["exclusiveMinimum"]:
            name = path or "root"
            return False, f"Number at {name} less than or equal to exclusiveMinimum ({data} <= {schema['exclusiveMinimum']})"
        if "exclusiveMaximum" in schema and data >= schema["exclusiveMaximum"]:
            name = path or "root"
            return False, f"Number at {name} greater than or equal to exclusiveMaximum ({data} >= {schema['exclusiveMaximum']})"

    # 5. Object constraints (recursive)
    if isinstance(data, dict):
        for req in schema.get("required", []):
            if req not in data:
                field_path = f"{path}.{req}" if path else req
                return False, f"Missing required property: '{field_path}'"

        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)

        for key, val in data.items():
            field_path = f"{path}.{key}" if path else key
            if key in properties:
                prop_schema = properties[key]
                if isinstance(prop_schema, dict):
                    valid, err = validate_json_schema(val, prop_schema, path=field_path)
                    if not valid:
                        return False, err
            else:
                if additional is False:
                    return False, f"Additional property '{field_path}' is not allowed"
                elif isinstance(additional, dict):
                    valid, err = validate_json_schema(val, additional, path=field_path)
                    if not valid:
                        return False, err

    # 6. Array constraints (recursive)
    if isinstance(data, list):
        if "minItems" in schema and len(data) < schema["minItems"]:
            name = path or "root"
            return False, f"Array at {name} has fewer items than minItems ({len(data)} < {schema['minItems']})"
        if "maxItems" in schema and len(data) > schema["maxItems"]:
            name = path or "root"
            return False, f"Array at {name} has more items than maxItems ({len(data)} > {schema['maxItems']})"
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(data):
                item_path = f"{path}[{idx}]"
                valid, err = validate_json_schema(item, items_schema, path=item_path)
                if not valid:
                    return False, err

    return True, None


def apply_schema_defaults(args: Any, schema: dict[str, Any]) -> Any:
    """Populate default or sensible fallback values for missing properties in tool arguments.

    If a tool defines a default value in its schema properties, or if a standard
    tool like ToolSearch omits an expected pagination/count property (e.g. max_results),
    this ensures the call is not dropped unnecessarily due to minor argument omissions.
    """
    if not isinstance(args, dict) or not isinstance(schema, dict):
        return args
    props = schema.get("properties")
    if not isinstance(props, dict):
        return args

    result = dict(args)
    required = set(schema.get("required", [])) if isinstance(schema.get("required"), list) else set()

    for prop_name, prop_schema in props.items():
        if isinstance(prop_schema, dict):
            if prop_name not in result:
                if "default" in prop_schema:
                    result[prop_name] = prop_schema["default"]
                elif prop_name in required:
                    # Provide sensible canonical defaults for common agent parameters
                    prop_type = prop_schema.get("type")
                    if prop_type == "integer" or prop_type == "number":
                        if prop_name == "max_results":
                            result[prop_name] = 5
                        elif prop_name == "limit":
                            result[prop_name] = 10
                    elif prop_type == "boolean":
                        result[prop_name] = False
                    elif prop_type == "string" and prop_name in ("command", "cmd", "query", "input", "prompt", "path"):
                        result[prop_name] = ""
                    elif prop_type == "array":
                        result[prop_name] = []
                    elif prop_type == "object":
                        result[prop_name] = {}
            elif isinstance(result[prop_name], dict) and prop_schema.get("type") == "object":
                result[prop_name] = apply_schema_defaults(result[prop_name], prop_schema)

    return result


def validate_tool_arguments(args: Any, schema: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate parsed tool arguments against a JSON schema."""
    if not isinstance(args, dict):
        return False, "Tool arguments must be a JSON object (dictionary)"
    return validate_json_schema(args, schema)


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
        + TOOL_FOLLOW_THROUGH_INSTRUCTION + " "
        + choice_text + " If you need a tool, respond only with this exact structure: "
        '<tool_call>{"name":"tool_name","arguments":{}}</tool_call>. '
        "Do not invent tool names or arguments. If no tool is needed, answer normally."
    )


def _parse_qwen_function_call(text: str) -> list[dict[str, Any]]:
    """Parse Qwen-style XML function calls, including hybrid JSON-in-tag variants."""
    results: list[dict[str, Any]] = []
    fn_pattern = re.compile(r"<function=([a-zA-Z0-9_\-]+)(.*?)(?:</function>|$)", re.DOTALL)
    param_pattern = re.compile(r"<parameter=([a-zA-Z0-9_\-]+)>(.*?)(?:</parameter>|$)", re.DOTALL)
    for fn_match in fn_pattern.finditer(text):
        name = fn_match.group(1).strip()
        rest = fn_match.group(2)
        if rest.startswith(">"):
            body = rest[1:]
            args: dict[str, Any] = {}
            for p_match in param_pattern.finditer(body):
                p_name = p_match.group(1).strip()
                p_val = p_match.group(2).strip()
                try:
                    args[p_name] = json.loads(p_val)
                except Exception:
                    args[p_name] = p_val
            results.append({"name": name, "arguments": args})
        else:
            # Handle hybrid malformed tag: <function=Bash","arguments:{"command":"..."}\n</parameter>
            brace_idx = rest.find("{")
            if brace_idx != -1:
                try:
                    parsed_args, _ = json.JSONDecoder().raw_decode(rest[brace_idx:])
                    if isinstance(parsed_args, dict):
                        results.append({"name": name, "arguments": parsed_args})
                except Exception:
                    pass
    return results


def parse_tool_output(
    output: str,
    tools: list[dict[str, Any]],
    choice: Any = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract validated tagged JSON calls; preserve ordinary text verbatim."""
    if not tools:
        return output.strip(), []
    tools_by_name = {tool["name"]: tool for tool in tools if "name" in tool}
    allowed = set(tools_by_name.keys())
    calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    pattern = re.compile(
        r"\\?<tool_call>(.*?)(?:\\?</tool_call>\\?|(?=\\?<tool_call>)|$)"
        r"|<\|tool_call\|>(.*?)(?:<\|/tool_call\|>|$)"
        r"|\[TOOL_CALLS\]\s*(\[.*?\])"
        r"|<｜tool▁call▁begin｜>(.*?)<｜tool▁call▁end｜>"
        r"|<\|action_start\|><\|plugin\|>(.*?)<\|action_end\|>"
        r"|(<function=[a-zA-Z0-9_\-]+>.*?(?:</function>|$))",
        re.DOTALL,
    )
    for match in pattern.finditer(output):
        raw = next((g for g in match.groups() if g is not None), "").strip()

        # Strip markdown code blocks like ```json ... ``` inside tool calls
        if raw.startswith("```"):
            lines = raw.splitlines()
            if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
                raw = "\n".join(lines[1:-1]).strip()

        # Qwen-style XML tool calls: <function=name><parameter=k>v</parameter></function>
        if "<function=" in raw:
            parsed = _parse_qwen_function_call(raw)
        # DeepSeek's native tool-call form places the function name before a
        # separator and JSON arguments after it.
        elif "<｜tool▁sep｜>" in raw:
            name, raw_args = raw.split("<｜tool▁sep｜>", 1)
            raw_args = raw_args.strip()
            if raw_args.startswith("```"):
                lines = raw_args.splitlines()
                if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
                    raw_args = "\n".join(lines[1:-1]).strip()
            try:
                parsed = {"name": name.strip(), "arguments": json.loads(raw_args)}
            except json.JSONDecodeError:
                continue
        else:
            try:
                parsed = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                # Recover comma-separated or unclosed multi-object tool calls:
                # e.g. {"name":"Read","arguments":{...}, {"name":"Read","arguments":{...}}
                recovered: list[dict[str, Any]] = []
                decoder = json.JSONDecoder()
                for m in re.finditer(r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"(?:arguments|parameters|input)"\s*:\s*', raw):
                    try:
                        args_obj, _ = decoder.raw_decode(raw[m.end():])
                        if isinstance(args_obj, dict):
                            recovered.append({"name": m.group(1), "arguments": args_obj})
                    except Exception:
                        continue
                if not recovered:
                    continue
                parsed = recovered
        candidates = parsed if isinstance(parsed, list) else [parsed]
        parsed_calls: list[dict[str, Any]] = []
        for item in candidates:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("function", {}).get("name")
            args = item.get("arguments", item.get("parameters", item.get("input", {})))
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

            # Populate defaults for missing fields from schema if available
            tool_def = tools_by_name.get(name, {})
            schema = tool_def.get("input_schema", {})
            args = apply_schema_defaults(args, schema)

            # Validate against tool's JSON schema
            is_valid, err_msg = validate_tool_arguments(args, schema)
            if not is_valid:
                logger.warning("Tool call '%s' failed schema validation: %s", name, err_msg)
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


def anthropic_messages(messages: Any) -> list[dict[str, Any]]:
    """Convert Anthropic turns into native assistant tool calls and tool results."""
    out: list[dict[str, Any]] = []
    if not isinstance(messages, list):
        return out
    tool_names: dict[str, str] = {}

    def result_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return str(content) if content is not None else ""
        parts: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "tool_reference" and part.get("tool_name"):
                parts.append(f"Available tool: {part['tool_name']}")
            elif part.get("type") == "text" and part.get("text"):
                parts.append(str(part["text"]))
        return "\n".join(parts)

    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            out.append({"role": role, "content": str(content)})
            continue

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        pending_user_text: list[str] = []

        def flush_user_text() -> None:
            if pending_user_text:
                out.append({"role": "user", "content": "\n".join(pending_user_text)})
                pending_user_text.clear()

        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                value = str(block.get("text", ""))
                if role == "user":
                    pending_user_text.append(value)
                else:
                    text_parts.append(value)
            elif kind == "tool_use" and role == "assistant":
                tool_id = str(block.get("id", ""))
                name = str(block.get("name", ""))
                arguments = block.get("input", {})
                if not isinstance(arguments, dict):
                    arguments = {}
                if tool_id and name:
                    tool_names[tool_id] = name
                tool_calls.append({
                    "id": tool_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                })
            elif kind == "tool_result" and role == "user":
                flush_user_text()
                tool_id = str(block.get("tool_use_id", ""))
                result = result_text(block.get("content", ""))
                if block.get("is_error"):
                    result = "Tool execution failed: " + result
                tool_message: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": tool_id,
                    "content": result,
                }
                if tool_names.get(tool_id):
                    tool_message["name"] = tool_names[tool_id]
                out.append(tool_message)

        if role == "user":
            flush_user_text()
        elif text_parts or tool_calls:
            assistant_message: dict[str, Any] = {
                "role": role,
                "content": "\n".join(text_parts),
            }
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            out.append(assistant_message)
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
