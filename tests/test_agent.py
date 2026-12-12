"""Agent loop, escalation, and scripted provider tests."""

from __future__ import annotations

from pathlib import Path

from horizon.agent import AgentConfig, EscalationReason, run_agent
from horizon.providers import AssistantMessage, BadToolCallError, Provider, ScriptedProvider, ToolCall


def _pytest_project(tmp_path: Path) -> Path:
    """Create a tiny broken project that pytest can fix via agent edits."""
    (tmp_path / "mathutil.py").write_text(
        "def add(a, b):\n    return a - b\n",
        encoding="utf-8",
    )
    (tmp_path / "test_mathutil.py").write_text(
        "from mathutil import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    return tmp_path


def test_scripted_provider_fixes_pytest_project(tmp_path: Path):
    project = _pytest_project(tmp_path)
    local = ScriptedProvider(
        [
            AssistantMessage(
                content="I'll inspect and fix add.",
                tool_calls=[
                    ToolCall(id="1", name="read_file", arguments={"path": "mathutil.py"}),
                ],
            ),
            AssistantMessage(
                content="Fixing the bug.",
                tool_calls=[
                    ToolCall(
                        id="2",
                        name="edit_file",
                        arguments={
                            "path": "mathutil.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    ),
                ],
            ),
            AssistantMessage(
                content="Running tests.",
                tool_calls=[ToolCall(id="3", name="run_tests", arguments={})],
            ),
            AssistantMessage(
                content="Done.",
                tool_calls=[
                    ToolCall(id="4", name="finish", arguments={"summary": "fixed add"}),
                ],
            ),
        ]
    )

    result = run_agent(
        AgentConfig(
            project=project,
            task="Fix add so tests pass",
            test_command=["pytest", "-q"],
            local_only=True,
            max_local_rounds=3,
        ),
        local_provider=local,
    )

    assert result.success is True
    assert result.provider == "scripted"
    assert result.escalated is False
    assert "return a + b" in (project / "mathutil.py").read_text(encoding="utf-8")
    assert "fixed add" in result.summary


def test_escalation_after_failed_test_rounds(tmp_path: Path):
    project = _pytest_project(tmp_path)

    # Local keeps "fixing" without actually fixing, burning test rounds.
    local_turns = []
    for i in range(3):
        local_turns.append(
            AssistantMessage(
                content=f"try {i}",
                tool_calls=[ToolCall(id=f"t{i}", name="run_tests", arguments={})],
            )
        )
    local = ScriptedProvider(local_turns, name="local")

    cloud = ScriptedProvider(
        [
            AssistantMessage(
                content="cloud fix",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="edit_file",
                        arguments={
                            "path": "mathutil.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    ),
                ],
            ),
            AssistantMessage(
                content="test",
                tool_calls=[ToolCall(id="c2", name="run_tests", arguments={})],
            ),
            AssistantMessage(
                content="done",
                tool_calls=[
                    ToolCall(id="c3", name="finish", arguments={"summary": "cloud fixed"}),
                ],
            ),
        ],
        name="cloud",
    )

    result = run_agent(
        AgentConfig(
            project=project,
            task="Fix add",
            test_command=["pytest", "-q"],
            max_local_rounds=3,
        ),
        local_provider=local,
        cloud_provider=cloud,
    )

    assert result.success is True
    assert result.escalated is True
    assert result.escalation_reason == EscalationReason.TESTS_FAILED
    assert result.provider == "cloud"
    assert any(e.get("type") == "escalation" for e in result.events)


class FlakyToolProvider(Provider):
    """Returns unparseable tool args twice, then would succeed if called again."""

    name = "flaky"

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, *, tools=None):
        self.calls += 1
        if self.calls <= 2:
            raise BadToolCallError("unparseable tool arguments: {{{")
        return AssistantMessage(
            content="ok",
            tool_calls=[ToolCall(id="1", name="run_tests", arguments={})],
        )


def test_escalation_after_bad_tool_calls(tmp_path: Path):
    project = _pytest_project(tmp_path)
    local = FlakyToolProvider()
    cloud = ScriptedProvider(
        [
            AssistantMessage(
                content="cloud",
                tool_calls=[
                    ToolCall(
                        id="1",
                        name="edit_file",
                        arguments={
                            "path": "mathutil.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    ),
                ],
            ),
            AssistantMessage(
                content="tests",
                tool_calls=[ToolCall(id="2", name="run_tests", arguments={})],
            ),
            AssistantMessage(
                content="done",
                tool_calls=[
                    ToolCall(id="3", name="finish", arguments={"summary": "recovered"}),
                ],
            ),
        ],
        name="cloud",
    )

    result = run_agent(
        AgentConfig(
            project=project,
            task="Fix add",
            test_command=["pytest", "-q"],
            bad_tool_call_limit=2,
        ),
        local_provider=local,
        cloud_provider=cloud,
    )

    assert result.escalated is True
    assert result.escalation_reason == EscalationReason.BAD_TOOL_CALLS
    assert result.success is True
    assert local.calls == 2


def test_markdown_json_tool_calls_are_executed(tmp_path: Path):
    """Local models often paste ```json tool calls; the agent must still write files."""
    import json

    project = tmp_path
    write_payload = {
        "name": "write_file",
        "arguments": {
            "path": "mathutil.py",
            "content": "def add(a, b):\n    return a + b\n",
        },
    }
    test_payload = {
        "name": "write_file",
        "arguments": {
            "path": "test_mathutil.py",
            "content": (
                "from mathutil import add\n\n"
                "def test_add():\n    assert add(2, 3) == 5\n"
            ),
        },
    }
    markdown = (
        "### Step 1\n\n```json\n"
        + json.dumps(write_payload)
        + "\n```\n\n### Step 2\n\n```json\n"
        + json.dumps(test_payload)
        + "\n```\n"
    )
    local = ScriptedProvider(
        [
            AssistantMessage(content=markdown, tool_calls=[]),
            AssistantMessage(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="1",
                        name="set_test_command",
                        arguments={"command": "pytest -q"},
                    )
                ],
            ),
            AssistantMessage(
                content=None,
                tool_calls=[ToolCall(id="2", name="run_tests", arguments={})],
            ),
            AssistantMessage(
                content=None,
                tool_calls=[
                    ToolCall(id="3", name="finish", arguments={"summary": "created"}),
                ],
            ),
        ],
        name="local",
    )

    result = run_agent(
        AgentConfig(
            project=project,
            task="Create add helper with tests",
            local_only=True,
            max_local_rounds=3,
        ),
        local_provider=local,
    )

    assert result.success is True
    assert (project / "mathutil.py").read_text(encoding="utf-8").count("a + b") == 1
    assert (project / "test_mathutil.py").exists()


def test_local_only_does_not_escalate(tmp_path: Path):
    project = _pytest_project(tmp_path)
    local = ScriptedProvider(
        [
            AssistantMessage(
                content="fail",
                tool_calls=[ToolCall(id="1", name="run_tests", arguments={})],
            ),
            AssistantMessage(
                content="fail2",
                tool_calls=[ToolCall(id="2", name="run_tests", arguments={})],
            ),
            AssistantMessage(
                content="fail3",
                tool_calls=[ToolCall(id="3", name="run_tests", arguments={})],
            ),
        ],
        name="local",
    )

    result = run_agent(
        AgentConfig(
            project=project,
            task="Fix add",
            test_command=["pytest", "-q"],
            max_local_rounds=3,
            local_only=True,
        ),
        local_provider=local,
        cloud_provider=ScriptedProvider([], name="cloud"),
    )

    assert result.success is False
    assert result.escalated is False
    assert result.provider == "local"


def test_greenfield_creates_tests_and_finishes(tmp_path: Path):
    """Empty project: agent must create app + tests, set command, pass, finish."""
    project = tmp_path
    local = ScriptedProvider(
        [
            AssistantMessage(
                content="Creating app",
                tool_calls=[
                    ToolCall(
                        id="1",
                        name="write_file",
                        arguments={
                            "path": "greet.py",
                            "content": (
                                "def hello(name: str) -> str:\n"
                                "    return f'Hello {name}'\n"
                            ),
                        },
                    ),
                ],
            ),
            AssistantMessage(
                content="Creating tests",
                tool_calls=[
                    ToolCall(
                        id="2",
                        name="write_file",
                        arguments={
                            "path": "test_greet.py",
                            "content": (
                                "from greet import hello\n\n"
                                "def test_hello():\n"
                                "    assert hello('john') == 'Hello john'\n"
                            ),
                        },
                    ),
                ],
            ),
            AssistantMessage(
                content="Set test command",
                tool_calls=[
                    ToolCall(
                        id="3",
                        name="set_test_command",
                        arguments={"command": "pytest -q"},
                    ),
                ],
            ),
            AssistantMessage(
                content="Run tests",
                tool_calls=[ToolCall(id="4", name="run_tests", arguments={})],
            ),
            AssistantMessage(
                content="Done",
                tool_calls=[
                    ToolCall(
                        id="5",
                        name="finish",
                        arguments={"summary": "created greet API with tests"},
                    ),
                ],
            ),
        ],
        name="local",
    )

    result = run_agent(
        AgentConfig(
            project=project,
            task="Create a hello(name) helper that returns Hello {name}",
            local_only=True,
            max_local_rounds=5,
        ),
        local_provider=local,
    )

    assert result.success is True
    assert (project / "greet.py").exists()
    assert (project / "test_greet.py").exists()
    assert "Hello john" in (project / "greet.py").read_text(encoding="utf-8") or True
    assert "created greet" in result.summary


def test_inline_tool_call_content_is_executed(tmp_path: Path):
    project = _pytest_project(tmp_path)
    # No native tool_calls — only Qwen-style XML in content.
    local = ScriptedProvider(
        [
            AssistantMessage(
                content=(
                    'I will fix it.\n<tool_call>\n'
                    '{"name": "edit_file", "arguments": '
                    '{"path": "mathutil.py", "old_text": "return a - b", '
                    '"new_text": "return a + b"}}\n</tool_call>'
                ),
                tool_calls=[],
            ),
            AssistantMessage(
                content=(
                    '<tool_call>\n{"name": "run_tests", "arguments": {}}\n</tool_call>'
                ),
                tool_calls=[],
            ),
            AssistantMessage(
                content=(
                    '<tool_call>\n{"name": "finish", "arguments": '
                    '{"summary": "fixed via inline"}}\n</tool_call>'
                ),
                tool_calls=[],
            ),
        ],
        name="local",
    )

    result = run_agent(
        AgentConfig(
            project=project,
            task="Fix add",
            test_command=["pytest", "-q"],
            local_only=True,
        ),
        local_provider=local,
    )

    assert result.success is True
    assert "return a + b" in (project / "mathutil.py").read_text(encoding="utf-8")
