from agent_harness.providers.ollama_provider import OllamaProvider, recover_text_tool_call

TOOLS = ["read_file", "write_file"]


def test_recovers_clean_text_tool_call():
    calls = recover_text_tool_call('{"name": "read_file", "parameters": {"path": "a.txt"}}', TOOLS)
    assert calls[0].name == "read_file" and calls[0].arguments == {"path": "a.txt"}


def test_recovers_arguments_key_and_missing_colon():
    assert recover_text_tool_call('{"name":"read_file","arguments":{"path":"a"}}', TOOLS)[0].arguments == {"path": "a"}
    broken = '{"name":"read_file","parameters{"path":"notes.txt","start_line":1}}'
    assert recover_text_tool_call(broken, TOOLS)[0].arguments["path"] == "notes.txt"


def test_ignores_prose_unknown_tools_and_wrong_shapes():
    assert recover_text_tool_call("Here is the answer.", TOOLS) == []
    assert recover_text_tool_call('{"name": "rm_rf", "parameters": {}}', TOOLS) == []
    assert recover_text_tool_call('{"name": "read_file", "parameters": [{"a": 1}]}', TOOLS) == []
    assert recover_text_tool_call('{"answer": 42}', TOOLS) == []


def test_wire_conversion_pairs_tool_results():
    from agent_harness.messages import Message, ToolCall, ToolResult
    wire = OllamaProvider._to_wire("sys", [
        Message("user", "go"),
        Message("assistant", "", tool_calls=[ToolCall("1", "read_file", {"path": "a"})]),
        Message("tool", tool_results=[ToolResult("1", "read_file", "contents")]),
    ])
    assert [m["role"] for m in wire] == ["system", "user", "assistant", "tool"]
    assert wire[2]["tool_calls"][0]["function"]["arguments"] == {"path": "a"}
