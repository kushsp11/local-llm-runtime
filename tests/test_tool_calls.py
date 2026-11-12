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


def test_parse_multiple_unclosed_escaped_tool_call_tags():
    tools = [{
        "name": "Bash",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}, "description": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
    }]
    raw = r'\<tool_call>{"name":"Bash","arguments":{"command":"ls -la /tmp","description":"List root"}} \<tool_call>{"name":"Bash","arguments":{"command":"echo \"hello\"","description":"Say hello"}}'

    text, calls = parse_tool_output(raw, tools)

    assert text == ""
    assert [call["arguments"] for call in calls] == [
        {"command": "ls -la /tmp", "description": "List root"},
        {"command": 'echo "hello"', "description": "Say hello"},
    ]


def test_parse_qwen_native_template_tool_call_wrapper():
    tools = [{
        "name": "ToolSearch",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }]
    raw = """<tool_call>
<function=ToolSearch>
<parameter=query>
select:Read,Bash,Agent
</parameter>
</function>
</tool_call>"""

    text, calls = parse_tool_output(raw, tools)

    assert text == ""
    assert calls[0]["name"] == "ToolSearch"
    assert calls[0]["arguments"] == {"query": "select:Read,Bash,Agent"}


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


def test_anthropic_tool_search_references_are_preserved_in_replayed_result():
    messages = anthropic_messages([{
        "role": "user",
        "content": [{
            "type": "tool_result",
            "tool_use_id": "toolu_search",
            "content": [
                {"type": "tool_reference", "tool_name": "Read"},
                {"type": "tool_reference", "tool_name": "Agent"},
                {"type": "tool_reference", "tool_name": "ListAgents"},
                {"type": "tool_reference", "tool_name": "Bash"},
            ],
        }],
    }])

    assert "Read" in messages[0]["content"]
    assert "Agent" in messages[0]["content"]
    assert "ListAgents" in messages[0]["content"]
    assert "Bash" in messages[0]["content"]


def test_anthropic_tool_turn_replay_preserves_native_call_and_result_roles():
    messages = anthropic_messages([
        {
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "toolu_read",
                "name": "Read",
                "input": {"file_path": "README.md"},
            }],
        },
        {
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "toolu_read",
                "content": [{"type": "text", "text": "Project overview"}],
            }],
        },
    ])

    assert messages == [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "toolu_read",
                "type": "function",
                "function": {"name": "Read", "arguments": {"file_path": "README.md"}},
            }],
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_read",
            "name": "Read",
            "content": "Project overview",
        },
    ]


def test_tool_call_defaults_and_toolsearch_fallback():
    tools = [
        {
            "name": "ToolSearch",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query", "max_results"],
            },
        },
        {
            "name": "ToolSearchNoDefault",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query", "max_results"],
            },
        },
    ]

    # Model omitted max_results for ToolSearch with schema default: 5
    raw1 = '<tool_call>{"name":"ToolSearch","arguments":{"query":"find files"}}</tool_call>'
    text1, calls1 = parse_tool_output(raw1, tools)
    assert len(calls1) == 1
    assert calls1[0]["name"] == "ToolSearch"
    assert calls1[0]["arguments"] == {"query": "find files", "max_results": 5}

    # Model omitted max_results for ToolSearch without explicit schema default
    raw2 = '<tool_call>{"name":"ToolSearchNoDefault","arguments":{"query":"search code"}}</tool_call>'
    text2, calls2 = parse_tool_output(raw2, tools)
    assert len(calls2) == 1
    assert calls2[0]["name"] == "ToolSearchNoDefault"
    assert calls2[0]["arguments"] == {"query": "search code", "max_results": 5}

    # Model called Bash with empty arguments {}
    bash_tools = [
        {
            "name": "Bash",
            "input_schema": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        }
    ]
    raw_bash = '<tool_call>{"name":"Bash","arguments":{}}</tool_call>'
    text_bash, calls_bash = parse_tool_output(raw_bash, bash_tools)
    assert len(calls_bash) == 1
    assert calls_bash[0]["name"] == "Bash"
    assert calls_bash[0]["arguments"] == {"command": ""}


def test_parse_qwen_xml_function_call():
    tools = [
        {
            "name": "Bash",
            "input_schema": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
        {
            "name": "ToolSearch",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    ]

    # Nested in <tool_call>
    qwen_raw_1 = (
        "Let me check files.\n"
        "<tool_call>\n"
        "<function=Bash>\n"
        "<parameter=command>\n"
        "ls -la\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    text1, calls1 = parse_tool_output(qwen_raw_1, tools)
    assert text1 == "Let me check files."
    assert len(calls1) == 1
    assert calls1[0]["name"] == "Bash"
    assert calls1[0]["arguments"] == {"command": "ls -la"}

    # Direct <function=...> without <tool_call> wrapper
    qwen_raw_2 = (
        "Searching tools:\n"
        "<function=ToolSearch>\n"
        "<parameter=query>code exploration</parameter>\n"
        "<parameter=max_results>10</parameter>\n"
        "</function>"
    )
    text2, calls2 = parse_tool_output(qwen_raw_2, tools)
    assert text2 == "Searching tools:"
    assert len(calls2) == 1
    assert calls2[0]["name"] == "ToolSearch"
    assert calls2[0]["arguments"] == {"query": "code exploration", "max_results": 10}
