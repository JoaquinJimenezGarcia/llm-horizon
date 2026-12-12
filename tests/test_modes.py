"""Task mode detection and ask-mode behavior."""

from pathlib import Path

from horizon.agent import AgentConfig, run_agent
from horizon.modes import TaskMode, resolve_mode
from horizon.providers import AssistantMessage, ScriptedProvider, ToolCall
from horizon.tools import ProjectTools


def test_resolve_mode_auto_ask():
    assert resolve_mode("return the documentation about how to run it", "auto") == TaskMode.ASK
    assert resolve_mode("explain how to run this", "auto") == TaskMode.ASK
    assert resolve_mode("how to run without changing anything", "auto") == TaskMode.ASK


def test_resolve_mode_auto_agent():
    assert resolve_mode("Create a GoLang API that returns Hello", "auto") == TaskMode.AGENT
    assert resolve_mode("fix the bug in main.go", "auto") == TaskMode.AGENT


def test_resolve_mode_explicit():
    assert resolve_mode("Create an API", "ask") == TaskMode.ASK
    assert resolve_mode("how to run it", "agent") == TaskMode.AGENT


def test_ask_mode_finish_without_tests(tmp_path: Path):
    (tmp_path / "README.md").write_text("# App\n\nRun: go run .\n", encoding="utf-8")
    local = ScriptedProvider(
        [
            AssistantMessage(
                content=None,
                tool_calls=[
                    ToolCall(id="1", name="read_file", arguments={"path": "README.md"}),
                ],
            ),
            AssistantMessage(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="2",
                        name="finish",
                        arguments={"summary": "Run with: go run ."},
                    )
                ],
            ),
        ],
        name="local",
    )
    result = run_agent(
        AgentConfig(
            project=tmp_path,
            task="return the documentation about how to run it",
            mode="ask",
            local_only=True,
        ),
        local_provider=local,
    )
    assert result.success is True
    assert result.mode == "ask"
    assert "go run" in result.summary
    assert result.diff == "(no file changes yet)" or "no file changes" in result.diff


def test_ask_mode_blocks_writes(tmp_path: Path):
    tools = ProjectTools(
        root=tmp_path,
        test_command=None,
        require_tests_to_finish=False,
        allow_mutations=False,
    )
    result = tools.write_file("x.go", "package main\n")
    assert result.ok is False
    assert "ask mode" in result.content
    assert not (tmp_path / "x.go").exists()
