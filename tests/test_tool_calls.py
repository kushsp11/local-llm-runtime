from llmrt.server.tool_calls import (
    anthropic_messages,
    normalize_tools,
    parse_tool_output,
    responses_messages,
    tool_prompt,
)


def test_parse_tagged_tool_call_and_leave_surrounding_text():
    tools = [{"name": "read", "input_schema": {"type": "object"}}]
    text, calls = parse_tool_output(
        'Checking. <tool_call>{"name":"read","arguments":{"path":"a"}}</tool_call>',
        tools,
    )
    assert text == "Checking."
    assert calls[0]["name"] == "read"
    assert calls[0]["arguments"] == {"path": "a"}


def test_parse_common_model_tool_call_formats():
    tools = [{"name": "run", "input_schema": {"type": "object"}}]
    _, mistral_calls = parse_tool_output('[TOOL_CALLS] [{"name":"run","arguments":{"cmd":"pwd"}}]', tools)
    _, deepseek_calls = parse_tool_output(
        '<｜tool▁call▁begin｜>run<｜tool▁sep｜>{"cmd":"pwd"}<｜tool▁call▁end｜>', tools
    )
    assert mistral_calls[0]["arguments"] == {"cmd": "pwd"}
    assert deepseek_calls[0]["arguments"] == {"cmd": "pwd"}


def test_unknown_tool_or_wrong_forced_tool_is_not_emitted():
    tools = [{"name": "read", "input_schema": {"type": "object"}}]
    raw = '<tool_call>{"name":"write","arguments":{}}</tool_call>'
    text, calls = parse_tool_output(raw, tools)
    assert text == raw
    assert calls == []

    raw = '<tool_call>{"name":"read","arguments":{}}</tool_call>'
    _, calls = parse_tool_output(raw, tools, {"type": "tool", "name": "delete"})
    assert calls == []


def test_normalize_tool_schemas_and_replay_tool_results():
    anthropic = normalize_tools([{"name": "read", "input_schema": {"type": "object"}}], "anthropic")
    responses = normalize_tools([{"type": "function", "name": "read", "parameters": {"type": "object"}}], "responses")
    assert anthropic[0]["name"] == responses[0]["name"] == "read"
    assert "<tool_call>" in tool_prompt(anthropic)

    a_messages = anthropic_messages([{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "file data"}]}])
    r_messages = responses_messages([{"type": "function_call_output", "call_id": "c1", "output": "file data"}])
    assert "file data" in a_messages[0]["content"]
    assert "file data" in r_messages[0]["content"]
