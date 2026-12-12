"""Sandbox and project tool tests."""

from pathlib import Path

import pytest

from horizon.tools import ProjectTools, detect_test_command


def test_path_escape_rejected(tmp_path: Path):
    tools = ProjectTools(root=tmp_path, test_command=["pytest", "-q"])
    result = tools.dispatch("list_dir", {"path": "../outside"})
    assert result.ok is False
    assert "escapes" in result.content.lower() or "project root" in result.content.lower()


def test_secret_write_refused(tmp_path: Path):
    tools = ProjectTools(root=tmp_path, test_command=["pytest", "-q"])
    result = tools.write_file(".env", "SECRET=1")
    assert result.ok is False
    assert "secret" in result.content.lower()
    assert not (tmp_path / ".env").exists()

    result = tools.write_file("certs/server.pem", "data")
    assert result.ok is False


def test_edit_file_requires_exact_once(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_text("x = 1\nx = 1\n", encoding="utf-8")
    tools = ProjectTools(root=tmp_path, test_command=["pytest", "-q"])

    multi = tools.edit_file("app.py", "x = 1", "x = 2")
    assert multi.ok is False
    assert "2 times" in multi.content

    target.write_text("x = 1\ny = 2\n", encoding="utf-8")
    ok = tools.edit_file("app.py", "x = 1", "x = 2")
    assert ok.ok is True
    assert "x = 2" in target.read_text(encoding="utf-8")


def test_finish_requires_passing_tests(tmp_path: Path):
    tools = ProjectTools(root=tmp_path, test_command=["pytest", "-q"])
    denied = tools.finish("done")
    assert denied.ok is False
    assert denied.finished is False

    tools.last_tests_passed = True
    allowed = tools.finish("all good")
    assert allowed.ok is True
    assert allowed.finished is True


def test_detect_pytest(tmp_path: Path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_foo.py").write_text("def test_foo():\n    assert True\n", encoding="utf-8")
    cmd = detect_test_command(tmp_path)
    assert cmd == ["pytest", "-q"]


def test_snapshot_diff(tmp_path: Path):
    path = tmp_path / "a.txt"
    path.write_text("hello\n", encoding="utf-8")
    tools = ProjectTools(root=tmp_path, test_command=["pytest", "-q"])
    tools.edit_file("a.txt", "hello", "world")
    diff = tools.snapshot_diff()
    assert "hello" in diff
    assert "world" in diff


def test_write_go_file_autocreates_gomod(tmp_path: Path):
    tools = ProjectTools(root=tmp_path, test_command=None)
    result = tools.write_file("main.go", "package main\n\nfunc main() {}\n")
    assert result.ok is True
    assert (tmp_path / "go.mod").exists()
    text = (tmp_path / "go.mod").read_text(encoding="utf-8")
    assert text.startswith("module ")
    assert "require" not in text
    assert tools.test_command == ["go", "test", "./..."]


def test_go_run_tests_without_sources_does_not_burn_round(tmp_path: Path):
    tools = ProjectTools(root=tmp_path, test_command=["go", "test", "./..."])
    result = tools.run_tests()
    assert result.tests_passed is False
    assert tools.test_rounds_failed == 0
    assert "no Go source" in result.content


def test_set_test_command_allowlist(tmp_path: Path):
    tools = ProjectTools(root=tmp_path, test_command=None)
    assert tools.test_command is None

    bad = tools.set_test_command("rm -rf /")
    assert bad.ok is False
    assert "refusing" in bad.content

    ok = tools.set_test_command("go test ./...")
    assert ok.ok is True
    assert tools.test_command == ["go", "test", "./..."]


def test_write_gomod_auto_detects_test_command(tmp_path: Path):
    tools = ProjectTools(root=tmp_path, test_command=None)
    assert tools.test_command is None
    result = tools.write_file("go.mod", "module example\n\ngo 1.21\n")
    assert result.ok is True
    assert tools.test_command == ["go", "test", "./..."]
    assert "test command now" in result.content


def test_run_tests_without_command_does_not_count_failure(tmp_path: Path):
    tools = ProjectTools(root=tmp_path, test_command=None)
    result = tools.run_tests()
    assert result.ok is False
    assert result.tests_passed is None
    assert tools.test_rounds_failed == 0
    assert "set_test_command" in result.content
