"""Task modes: coding agent vs ask/docs (read-only)."""

from __future__ import annotations

import re
from enum import Enum

from horizon.tools import TOOL_SCHEMAS


class TaskMode(str, Enum):
    AGENT = "agent"
    ASK = "ask"


ASK_HINTS = re.compile(
    r"("
    r"\bdocs?\b|\bdocumentation\b|\breadme\b|"
    r"how\s+to\s+run|how\s+do\s+i\s+run|how\s+to\s+start|how\s+to\s+use|"
    r"\bexplain\b|\bdescribe\b|\bsummarize\b|\boverview\b|"
    r"what\s+does|without\s+chang|do\s+not\s+(edit|change|modify|write)|"
    r"don't\s+(edit|change|modify|write)|only\s+read|no\s+changes|"
    r"return\s+the\s+documentation|show\s+(me\s+)?(the\s+)?docs"
    r")",
    re.IGNORECASE,
)

GO_HINTS = re.compile(r"\b(go|golang)\b", re.IGNORECASE)

ASK_TOOLS = {"list_dir", "read_file", "search", "finish"}
AGENT_TOOLS = {spec["function"]["name"] for spec in TOOL_SCHEMAS}

ASK_SYSTEM_PROMPT = """You are Horizon in ASK mode (documentation / Q&A).

Rules:
1. Read the project with list_dir, read_file, and search only.
2. Do NOT edit files, create files, set test commands, or run tests.
3. Answer the user's question in the finish summary (clear, complete documentation).
4. ALWAYS use the tool API — never paste tool JSON in chat.
5. When you have enough information, call finish with the full answer as summary.
"""

AGENT_SYSTEM_PROMPT = """You are Horizon, a coding agent working on a local project.

Rules:
1. ALWAYS invoke tools through the API tool-calling interface. Never paste tool calls as
   markdown, ```json fences, or prose. Do not write {"name":...} in chat — call the tool.
2. Prefer edit_file with an exact old_text match that appears once. Use write_file for new files.
3. You MUST prove coding work with tests. If the project has no tests, create them with write_file.
4. After making changes, call run_tests. You may only call finish after run_tests exited 0.
5. Missing tests are NOT a reason to skip verification — write tests that prove the behavior.
6. Keep edits minimal. Put code in files via tools — never only in chat.
7. Paths are relative to the project root.
8. Call one or more tools every turn until finish succeeds.
9. Prefer standard libraries. For Go: stdlib net/http only unless the task requires more.
10. In Go strings: NEVER put raw " inside "...". Use raw string literals with backticks for JSON.
"""

GO_GREENFIELD_HINT = """
Go greenfield checklist (follow exactly):
1) write_file main.go — package main, stdlib only.
   - If the task shows /?name=john → read name with r.URL.Query().Get("name") (usually GET).
   - If the task says JSON POST body → decode JSON from r.Body on POST.
   - Return 200 and body like: Hello john
2) write_file main_test.go — SAME package main (not main_test).
   - Use net/http/httptest.
   - For query params: httptest.NewRequest("GET", "/?name=john", nil)
   - For JSON body use a raw string: strings.NewReader(`{"name":"john"}`)
   - Import everything you use (strings, etc.).
3) Horizon auto-creates a minimal go.mod when you write a .go file.
4) set_test_command "go test ./..." if needed, then run_tests until exit 0, then finish.
Do NOT add gin/echo/chi. Do NOT invent go.sum requirements.
"""


def resolve_mode(task: str, mode: str = "auto") -> TaskMode:
    normalized = (mode or "auto").strip().lower()
    if normalized == "ask":
        return TaskMode.ASK
    if normalized == "agent":
        return TaskMode.AGENT
    # auto
    if ASK_HINTS.search(task or ""):
        return TaskMode.ASK
    return TaskMode.AGENT


def tools_for_mode(mode: TaskMode) -> list[dict]:
    allowed = ASK_TOOLS if mode == TaskMode.ASK else AGENT_TOOLS
    return [spec for spec in TOOL_SCHEMAS if spec["function"]["name"] in allowed]


def looks_like_go_task(task: str) -> bool:
    return bool(GO_HINTS.search(task or ""))
