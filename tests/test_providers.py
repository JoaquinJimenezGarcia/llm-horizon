"""Provider helper tests."""

from horizon.providers import extract_tool_calls_from_content, leftover_assistant_text


def test_extract_qwen_tool_call_block():
    content = (
        "Sure.\n<tool_call>\n"
        '{"name": "write_file", "arguments": {"path": "a.go", "content": "package main\\n"}}\n'
        "</tool_call>"
    )
    calls = extract_tool_calls_from_content(content)
    assert len(calls) == 1
    assert calls[0].name == "write_file"
    assert calls[0].arguments["path"] == "a.go"


def test_extract_multiple_tool_calls():
    content = (
        '<tool_call>\n{"name": "list_dir", "arguments": {"path": "."}}\n</tool_call>\n'
        '<tool_call>\n{"name": "run_tests", "arguments": {}}\n</tool_call>'
    )
    calls = extract_tool_calls_from_content(content)
    assert [c.name for c in calls] == ["list_dir", "run_tests"]


def test_extract_markdown_json_fences_with_nested_braces():
    """Model dumps ```json tool calls in chat; must parse write_file with code braces."""
    go_src = (
        "package main\n\n"
        "func handler(w http.ResponseWriter, r *http.Request) {\n"
        '\tfmt.Fprintf(w, "Hello %s", name)\n'
        "}\n"
    )
    payload = {
        "name": "write_file",
        "arguments": {"path": "main.go", "content": go_src},
    }
    import json

    content = (
        "### Step 1: Create the Go file\n\n"
        "```json\n"
        + json.dumps(payload)
        + "\n```\n\n"
        "### Step 2: Set the test command\n\n"
        '```json\n{"name": "set_test_command", "arguments": {"command": "go test ."}}\n```\n'
    )
    calls = extract_tool_calls_from_content(content)
    assert [c.name for c in calls] == ["write_file", "set_test_command"]
    assert calls[0].arguments["path"] == "main.go"
    assert "func handler" in calls[0].arguments["content"]
    assert calls[1].arguments["command"] == "go test ."


def test_extract_run_tests_without_arguments():
    content = '```json\n{"name": "run_tests"}\n```'
    calls = extract_tool_calls_from_content(content)
    assert len(calls) == 1
    assert calls[0].name == "run_tests"
    assert calls[0].arguments == {}


def test_leftover_assistant_text_strips_fences():
    content = 'Plan:\n```json\n{"name": "run_tests", "arguments": {}}\n```\nDone.'
    calls = extract_tool_calls_from_content(content)
    left = leftover_assistant_text(content, calls)
    assert left is not None
    assert "```" not in left
    assert "run_tests" not in left or "Plan" in left


def test_extract_empty_content():
    assert extract_tool_calls_from_content("") == []
    assert extract_tool_calls_from_content(None) == []


def test_loose_write_file_recovers_unescaped_quotes():
    """Model often emits ListenAndServe(\":8080\") without escaping — still recover."""
    content = (
        '{"name": "write_file", "arguments": {"content": "package main\\n\\n'
        'func main() {\\n\\tlog.Fatal(http.ListenAndServe(":8080", nil))\\n}\\n", '
        '"path": "main.go"}}'
    )
    calls = extract_tool_calls_from_content(content)
    assert len(calls) == 1
    assert calls[0].name == "write_file"
    assert calls[0].arguments["path"] == "main.go"
    assert "package main" in calls[0].arguments["content"]
    assert "ListenAndServe" in calls[0].arguments["content"]
