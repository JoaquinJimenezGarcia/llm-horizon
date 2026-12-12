"""Sandboxed project tools for the Horizon agent."""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

IGNORE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".tox",
    ".horizon",
}

SECRET_NAMES = {".env", ".env.local", ".env.production", "credentials.json", "secrets.json"}
SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx")

MAX_READ_CHARS = 24_000
MAX_SEARCH_HITS = 40
MAX_TREE_ENTRIES = 200
DEFAULT_TEST_TIMEOUT = 120

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories under a project-relative path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path. Use '.' for project root.",
                    },
                    "depth": {
                        "type": "integer",
                        "description": "How deep to recurse (default 2).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file. Optional 1-based line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search for a regex pattern in project text files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {
                        "type": "string",
                        "description": "Optional subdirectory to search under.",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace exactly one occurrence of old_text with new_text in a file. "
                "old_text must match exactly once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file or overwrite an existing file with content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_test_command",
            "description": (
                "Set the argv used by run_tests. Required for greenfield projects "
                "until go.mod / package.json / etc. exists. "
                "Examples: 'go test ./...', 'pytest -q', 'npm test'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Whitespace-separated test command.",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the project's configured test command.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": (
                "Mark the task complete. Only accepted after the most recent "
                "run_tests exited 0."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                },
                "required": ["summary"],
            },
        },
    },
]

ALLOWED_TEST_BINARIES = {
    "pytest",
    "go",
    "npm",
    "npx",
    "cargo",
    "dotnet",
    "python",
    "python3",
    "py",
}


@dataclass
class ToolResult:
    ok: bool
    content: str
    finished: bool = False
    tests_passed: bool | None = None


@dataclass
class ProjectTools:
    root: Path
    test_command: list[str] | None = None
    test_timeout: int = DEFAULT_TEST_TIMEOUT
    snapshots: dict[str, str | None] = field(default_factory=dict)
    last_tests_passed: bool | None = None
    last_test_output: str = ""
    test_rounds_failed: int = 0
    require_tests_to_finish: bool = True
    allow_mutations: bool = True

    def __post_init__(self) -> None:
        self.root = self.root.resolve()
        if self.test_command is None:
            self.test_command = detect_test_command(self.root)

    def _reject_if_readonly(self, action: str) -> ToolResult | None:
        if self.allow_mutations:
            return None
        return ToolResult(
            False,
            f"ask mode: {action} is disabled. Use list_dir/read_file/search, then finish "
            "with the documentation answer in summary.",
        )

    def resolve_path(self, relative: str) -> Path:
        rel = relative.strip() or "."
        candidate = (self.root / rel).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise PermissionError(f"path escapes project root: {relative}") from exc
        return candidate

    def is_secret_path(self, path: Path) -> bool:
        name = path.name.lower()
        if name in SECRET_NAMES:
            return True
        return any(name.endswith(suf) for suf in SECRET_SUFFIXES)

    def _snapshot_before_write(self, path: Path) -> None:
        key = str(path.relative_to(self.root)).replace("\\", "/")
        if key not in self.snapshots:
            if path.exists() and path.is_file():
                try:
                    self.snapshots[key] = path.read_text(encoding="utf-8")
                except OSError:
                    self.snapshots[key] = None
            else:
                self.snapshots[key] = None

    def list_dir(self, path: str = ".", depth: int = 2) -> ToolResult:
        target = self.resolve_path(path)
        if not target.exists():
            return ToolResult(False, f"directory not found: {path}")
        if not target.is_dir():
            return ToolResult(False, f"not a directory: {path}")

        entries: list[str] = []

        def walk(current: Path, current_depth: int, prefix: str) -> None:
            if len(entries) >= MAX_TREE_ENTRIES:
                return
            try:
                children = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError as exc:
                entries.append(f"{prefix}<error: {exc}>")
                return
            for child in children:
                if child.name in IGNORE_DIRS:
                    continue
                rel = child.relative_to(self.root).as_posix()
                if child.is_dir():
                    entries.append(f"{prefix}{rel}/")
                    if current_depth < depth:
                        walk(child, current_depth + 1, prefix)
                else:
                    entries.append(f"{prefix}{rel}")
                if len(entries) >= MAX_TREE_ENTRIES:
                    entries.append("... truncated ...")
                    return

        walk(target, 1, "")
        if not entries:
            return ToolResult(True, "(empty)")
        return ToolResult(True, "\n".join(entries))

    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> ToolResult:
        target = self.resolve_path(path)
        if not target.exists() or not target.is_file():
            return ToolResult(False, f"file not found: {path}")
        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return ToolResult(False, f"binary or non-utf8 file: {path}")
        except OSError as exc:
            return ToolResult(False, f"read failed: {exc}")

        lines = text.splitlines()
        start = 1 if start_line is None else max(1, start_line)
        end = len(lines) if end_line is None else min(len(lines), end_line)
        if start > len(lines):
            return ToolResult(False, f"start_line {start} past end of file ({len(lines)} lines)")

        sliced = lines[start - 1 : end]
        numbered = [f"{i + start:>5}|{line}" for i, line in enumerate(sliced)]
        body = "\n".join(numbered)
        if len(body) > MAX_READ_CHARS:
            body = body[:MAX_READ_CHARS] + "\n... truncated ..."
        return ToolResult(True, body)

    def search(self, pattern: str, path: str = ".") -> ToolResult:
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return ToolResult(False, f"invalid regex: {exc}")

        base = self.resolve_path(path)
        hits: list[str] = []
        for file_path in _iter_text_files(base, self.root):
            try:
                content = file_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for i, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    rel = file_path.relative_to(self.root).as_posix()
                    hits.append(f"{rel}:{i}:{line.strip()}")
                    if len(hits) >= MAX_SEARCH_HITS:
                        hits.append("... truncated ...")
                        return ToolResult(True, "\n".join(hits))
        if not hits:
            return ToolResult(True, "no matches")
        return ToolResult(True, "\n".join(hits))

    def write_file(self, path: str, content: str) -> ToolResult:
        blocked = self._reject_if_readonly("write_file")
        if blocked:
            return blocked
        target = self.resolve_path(path)
        if self.is_secret_path(target):
            return ToolResult(False, f"refusing to write secret file: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        self._snapshot_before_write(target)
        target.write_text(content, encoding="utf-8")
        notes: list[str] = [f"wrote {path}"]
        if target.suffix == ".go":
            created = self._ensure_minimal_go_mod()
            if created:
                notes.append("auto-created minimal go.mod (stdlib only)")
        refreshed = self._maybe_refresh_test_command()
        if refreshed:
            notes.append(f"test command now: {' '.join(self.test_command or [])}")
        return ToolResult(True, "; ".join(notes))

    def _ensure_minimal_go_mod(self) -> bool:
        """Create a stdlib-only go.mod when missing. Returns True if created."""
        go_mod = self.root / "go.mod"
        if go_mod.exists():
            return False
        module_name = re.sub(r"[^a-zA-Z0-9._\-]", "-", self.root.name) or "app"
        body = f"module {module_name}\n\ngo 1.21\n"
        self._snapshot_before_write(go_mod)
        go_mod.write_text(body, encoding="utf-8")
        return True

    def _go_mod_tidy(self) -> str:
        try:
            result = subprocess.run(
                ["go", "mod", "tidy"],
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=self.test_timeout,
                shell=False,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            return f"go mod tidy failed: {exc}"
        out = ((result.stdout or "") + (result.stderr or "")).strip()
        return out or f"go mod tidy exit={result.returncode}"

    def _is_go_test_command(self) -> bool:
        if not self.test_command:
            return False
        return Path(self.test_command[0]).name.lower() in {"go", "go.exe"}

    def edit_file(self, path: str, old_text: str, new_text: str) -> ToolResult:
        blocked = self._reject_if_readonly("edit_file")
        if blocked:
            return blocked
        target = self.resolve_path(path)
        if self.is_secret_path(target):
            return ToolResult(False, f"refusing to write secret file: {path}")
        if not target.exists() or not target.is_file():
            return ToolResult(False, f"file not found: {path}")
        try:
            content = target.read_text(encoding="utf-8")
        except OSError as exc:
            return ToolResult(False, f"read failed: {exc}")

        count = content.count(old_text)
        if count == 0:
            return ToolResult(False, "old_text not found in file")
        if count > 1:
            return ToolResult(
                False,
                f"old_text matched {count} times; must match exactly once",
            )

        self._snapshot_before_write(target)
        target.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
        refreshed = self._maybe_refresh_test_command()
        msg = f"edited {path}"
        if refreshed:
            msg += f"; test command now: {' '.join(self.test_command or [])}"
        return ToolResult(True, msg)

    def _maybe_refresh_test_command(self) -> bool:
        """If no test command is set, try detecting one after project files appear."""
        if self.test_command:
            return False
        detected = detect_test_command(self.root)
        if detected:
            self.test_command = detected
            return True
        return False

    def set_test_command(self, command: str) -> ToolResult:
        blocked = self._reject_if_readonly("set_test_command")
        if blocked:
            return blocked
        argv = parse_test_command(command)
        if not argv:
            return ToolResult(False, "empty test command")
        binary = Path(argv[0]).name.lower()
        if binary.endswith(".exe"):
            binary = binary[:-4]
        if binary not in ALLOWED_TEST_BINARIES:
            allowed = ", ".join(sorted(ALLOWED_TEST_BINARIES))
            return ToolResult(
                False,
                f"refusing test binary {argv[0]!r}; allowed: {allowed}",
            )
        self.test_command = argv
        self.last_tests_passed = None
        return ToolResult(True, f"test command set to: {' '.join(argv)}")

    def _run_test_subprocess(self) -> tuple[int, str]:
        assert self.test_command is not None
        try:
            result = subprocess.run(
                self.test_command,
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=self.test_timeout,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return 1, f"tests timed out after {self.test_timeout}s"
        except FileNotFoundError:
            return 1, f"test executable not found: {self.test_command[0]}"
        output = (result.stdout or "") + (result.stderr or "")
        output = output.strip() or "(no output)"
        if len(output) > MAX_READ_CHARS:
            output = output[:MAX_READ_CHARS] + "\n... truncated ..."
        return result.returncode, output

    def run_tests(self) -> ToolResult:
        blocked = self._reject_if_readonly("run_tests")
        if blocked:
            return blocked
        if not self.test_command:
            self._maybe_refresh_test_command()
        if not self.test_command:
            return ToolResult(
                False,
                "no test command configured. Create tests and a project marker "
                "(go.mod, package.json, pyproject.toml, …) or call set_test_command "
                "with e.g. 'go test ./...' or 'pytest -q'. Missing tests are not a "
                "reason to skip verification — write tests that prove the behavior.",
            )

        # Remind the model to create code/tests before burning rounds.
        if self._is_go_test_command():
            go_files = [
                p
                for p in self.root.rglob("*.go")
                if not any(part in IGNORE_DIRS for part in p.parts)
            ]
            has_go = any(not p.name.endswith("_test.go") for p in go_files)
            has_go_tests = any(p.name.endswith("_test.go") for p in go_files)
            if not has_go:
                self.last_tests_passed = False
                msg = (
                    "no Go source files found. write_file main.go (and main_test.go) "
                    "before run_tests. This does not count as a failed test round."
                )
                self.last_test_output = msg
                return ToolResult(True, msg, tests_passed=False)
            if not has_go_tests:
                self.last_tests_passed = False
                msg = (
                    "no *_test.go files found. write_file a test (e.g. main_test.go) "
                    "that proves the API behavior, then call run_tests again. "
                    "This does not count as a failed test round."
                )
                self.last_test_output = msg
                return ToolResult(True, msg, tests_passed=False)

        code, output = self._run_test_subprocess()
        notes: list[str] = []

        if code != 0 and self._is_go_test_command():
            if "does not contain main module" in output or "go.mod file not found" in output:
                if self._ensure_minimal_go_mod():
                    notes.append("auto-created minimal go.mod")
                    code, output = self._run_test_subprocess()
            if code != 0 and (
                "missing go.sum" in output
                or "go mod download" in output
                or "go: updates to go.mod needed" in output
            ):
                tidy_out = self._go_mod_tidy()
                notes.append(f"ran go mod tidy ({tidy_out[:200]})")
                code, output = self._run_test_subprocess()

        passed = code == 0
        self.last_tests_passed = passed
        self.last_test_output = output
        if not passed:
            self.test_rounds_failed += 1

        header = f"exit_code={code} cmd={' '.join(self.test_command)}"
        if notes:
            header += " | " + "; ".join(notes)
        return ToolResult(True, f"{header}\n{output}", tests_passed=passed)

    def finish(self, summary: str) -> ToolResult:
        if self.require_tests_to_finish and self.last_tests_passed is not True:
            return ToolResult(
                False,
                "finish rejected: most recent run_tests did not exit 0 "
                "(or tests were never run). For documentation-only questions, "
                "use ask mode (--mode ask).",
            )
        if not (summary or "").strip():
            return ToolResult(False, "finish rejected: summary must not be empty")
        return ToolResult(
            True,
            summary,
            finished=True,
            tests_passed=self.last_tests_passed,
        )

    def dispatch(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            if name == "list_dir":
                return self.list_dir(
                    path=arguments.get("path", "."),
                    depth=int(arguments.get("depth", 2)),
                )
            if name == "read_file":
                return self.read_file(
                    path=arguments["path"],
                    start_line=arguments.get("start_line"),
                    end_line=arguments.get("end_line"),
                )
            if name == "search":
                return self.search(
                    pattern=arguments["pattern"],
                    path=arguments.get("path", "."),
                )
            if name == "edit_file":
                return self.edit_file(
                    path=arguments["path"],
                    old_text=arguments["old_text"],
                    new_text=arguments["new_text"],
                )
            if name == "write_file":
                return self.write_file(
                    path=arguments["path"],
                    content=arguments["content"],
                )
            if name == "set_test_command":
                return self.set_test_command(command=arguments["command"])
            if name == "run_tests":
                return self.run_tests()
            if name == "finish":
                return self.finish(summary=arguments.get("summary", "done"))
            return ToolResult(False, f"unknown tool: {name}")
        except KeyError as exc:
            return ToolResult(False, f"missing argument: {exc}")
        except PermissionError as exc:
            return ToolResult(False, str(exc))
        except Exception as exc:  # noqa: BLE001 — surface tool errors to the model
            return ToolResult(False, f"tool error: {exc}")

    def current_diff(self) -> str:
        git_diff = _try_git_diff(self.root)
        if git_diff is not None:
            return git_diff
        return self.snapshot_diff()

    def snapshot_diff(self) -> str:
        if not self.snapshots:
            return "(no file changes yet)"
        chunks: list[str] = []
        for rel, before in sorted(self.snapshots.items()):
            path = self.root / rel
            after: str | None
            if path.exists() and path.is_file():
                try:
                    after = path.read_text(encoding="utf-8")
                except OSError:
                    after = None
            else:
                after = None
            before_lines = (before or "").splitlines(keepends=True)
            after_lines = (after or "").splitlines(keepends=True)
            if before == after:
                continue
            label_a = f"a/{rel}" if before is not None else "/dev/null"
            label_b = f"b/{rel}" if after is not None else "/dev/null"
            diff = difflib.unified_diff(
                before_lines,
                after_lines,
                fromfile=label_a,
                tofile=label_b,
            )
            chunks.append("".join(diff) or f"--- {label_a}\n+++ {label_b}\n")
        return "\n".join(chunks) if chunks else "(no file changes yet)"


def detect_test_command(root: Path) -> list[str] | None:
    """Detect a test command for the project."""
    if (root / "pytest.ini").exists() or (root / "pyproject.toml").exists():
        # Prefer pytest when Python project markers exist and pytest is importable/runnable.
        if _looks_like_python_tests(root):
            return ["pytest", "-q"]
    if (root / "package.json").exists():
        try:
            data = json.loads((root / "package.json").read_text(encoding="utf-8"))
            scripts = data.get("scripts") or {}
            if "test" in scripts:
                return ["npm", "test"]
        except (OSError, json.JSONDecodeError):
            pass
    if (root / "Cargo.toml").exists():
        return ["cargo", "test"]
    if (root / "go.mod").exists():
        return ["go", "test", "./..."]
    if any(root.glob("*.sln")) or any(root.glob("*.csproj")):
        return ["dotnet", "test"]
    if _looks_like_python_tests(root):
        return ["pytest", "-q"]
    return None


def _looks_like_python_tests(root: Path) -> bool:
    for pattern in ("test_*.py", "*_test.py", "tests/test_*.py"):
        if any(root.rglob(pattern)):
            # ignore virtualenvs etc. by filtering
            for match in root.rglob(pattern):
                if any(part in IGNORE_DIRS for part in match.parts):
                    continue
                return True
    if (root / "tests").is_dir() or (root / "test").is_dir():
        return True
    return False


def _iter_text_files(base: Path, root: Path):
    if base.is_file():
        yield base
        return
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() in {
                ".png",
                ".jpg",
                ".jpeg",
                ".gif",
                ".webp",
                ".ico",
                ".exe",
                ".dll",
                ".so",
                ".dylib",
                ".bin",
                ".pdf",
                ".zip",
                ".gz",
                ".whl",
                ".pyc",
            }:
                continue
            yield path


def _try_git_diff(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "diff", "--", "."],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            shell=False,
        )
    except FileNotFoundError:
        return None
    if result.returncode != 0:
        return None
    text = (result.stdout or "").strip()
    # Also include untracked new files via status briefly
    status = subprocess.run(
        ["git", "status", "--short"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        shell=False,
    )
    extra = (status.stdout or "").strip()
    if not text and not extra:
        return "(no file changes yet)"
    parts = []
    if text:
        parts.append(text)
    if extra:
        parts.append("--- git status ---\n" + extra)
    return "\n".join(parts)


def parse_test_command(command: str) -> list[str]:
    """Split a user-provided test command into argv (simple whitespace split)."""
    return command.strip().split()
