"""Agent loop: local tools first, escalate to cloud when stuck."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from horizon.hardware import ollama_openai_base_url, resolve_local_model
from horizon.modes import (
    AGENT_SYSTEM_PROMPT,
    ASK_SYSTEM_PROMPT,
    GO_GREENFIELD_HINT,
    TaskMode,
    looks_like_go_task,
    resolve_mode,
    tools_for_mode,
)
from horizon.providers import (
    AssistantMessage,
    BadToolCallError,
    Provider,
    ProviderError,
    assistant_tool_message,
    extract_tool_calls_from_content,
    leftover_assistant_text,
    make_ollama_provider,
    make_openai_provider,
    tool_result_message,
)
from horizon.tools import ProjectTools, parse_test_command

EventCallback = Callable[[dict[str, Any]], None]


class EscalationReason(str, Enum):
    TESTS_FAILED = "tests_failed"
    BAD_TOOL_CALLS = "bad_tool_calls"
    TIMEOUT = "timeout"
    FORCED_CLOUD = "forced_cloud"
    NONE = "none"


@dataclass
class AgentResult:
    success: bool
    provider: str
    summary: str
    diff: str
    last_test_output: str
    escalated: bool
    escalation_reason: EscalationReason
    mode: str = TaskMode.AGENT.value
    events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AgentConfig:
    project: Path
    task: str
    test_command: list[str] | None = None
    max_local_rounds: int = 3
    max_cloud_rounds: int = 8
    max_steps_per_round: int = 20
    local_only: bool = False
    cloud_only: bool = False
    local_model: str = "horizon-coder"
    openai_model: str | None = None
    bad_tool_call_limit: int = 2
    mode: str = "auto"  # auto | agent | ask


def _emit(events: list[dict[str, Any]], callback: EventCallback | None, event: dict[str, Any]) -> None:
    events.append(event)
    if callback:
        callback(event)


def _build_initial_messages(
    tools: ProjectTools,
    task: str,
    mode: TaskMode,
) -> list[dict[str, Any]]:
    tree = tools.list_dir(".", depth=2)
    test_cmd = " ".join(tools.test_command) if tools.test_command else "(none detected)"

    if mode == TaskMode.ASK:
        user = (
            f"Mode: ASK (read-only documentation)\n"
            f"Project root: {tools.root}\n\n"
            f"File tree:\n{tree.content}\n\n"
            f"Question:\n{task}\n\n"
            "Read what you need, then call finish with the full answer in summary. "
            "Do not edit files or run tests."
        )
        return [
            {"role": "system", "content": ASK_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

    empty = tree.content.strip() == "(empty)"
    greenfield = ""
    if empty or not tools.test_command:
        greenfield = (
            "\nThis project looks empty or has no test command. "
            "Create the application files AND tests that prove the requested behavior.\n"
        )
        if looks_like_go_task(task) or empty:
            greenfield += GO_GREENFIELD_HINT

    user = (
        f"Mode: AGENT (edit + verify with tests)\n"
        f"Project root: {tools.root}\n"
        f"Detected test command: {test_cmd}\n\n"
        f"File tree:\n{tree.content}\n"
        f"{greenfield}\n"
        f"Task:\n{task}\n\n"
        "Solve the task. Create tests if needed. Run tests until they pass, then call finish."
    )
    return [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _cloud_handoff_messages(
    tools: ProjectTools,
    task: str,
    reason: EscalationReason,
    mode: TaskMode,
) -> list[dict[str, Any]]:
    if mode == TaskMode.ASK:
        return _build_initial_messages(tools, task, mode)

    test_cmd = " ".join(tools.test_command) if tools.test_command else "(none)"
    user = (
        "The local model could not finish this coding task. "
        f"Escalation reason: {reason.value}.\n\n"
        f"Project root: {tools.root}\n"
        f"Test command: {test_cmd}\n\n"
        f"Original task:\n{task}\n\n"
        f"Current diff:\n{tools.current_diff()}\n\n"
        f"Last test output:\n{tools.last_test_output or '(none)'}\n\n"
        "Continue from the current project state. Fix remaining issues, "
        "run tests until they pass, then call finish."
    )
    return [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _trim_messages(messages: list[dict[str, Any]], max_chars: int = 48_000) -> list[dict[str, Any]]:
    """Drop older tool results / read payloads when the transcript grows large."""
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= max_chars:
        return messages

    head = messages[:2]
    tail = messages[2:]
    while tail and sum(len(str(m.get("content") or "")) for m in head + tail) > max_chars:
        drop_idx = None
        for i, msg in enumerate(tail[:-4] if len(tail) > 4 else tail[:1]):
            if msg.get("role") == "tool":
                drop_idx = i
                break
        if drop_idx is None and tail:
            drop_idx = 0
        if drop_idx is None:
            break
        tail.pop(drop_idx)
    return head + tail


def run_provider_loop(
    provider: Provider,
    tools: ProjectTools,
    messages: list[dict[str, Any]],
    *,
    mode: TaskMode,
    max_rounds: int,
    max_steps: int,
    bad_tool_call_limit: int,
    events: list[dict[str, Any]],
    on_event: EventCallback | None,
    starting_failed_rounds: int | None = None,
) -> tuple[bool, str, EscalationReason]:
    """
    Run tool-calling rounds against one provider.

    Returns (success, summary, escalation_reason_if_should_stop_local).
    """
    failed_at_start = (
        tools.test_rounds_failed if starting_failed_rounds is None else starting_failed_rounds
    )
    bad_tool_calls = 0
    no_tool_streak = 0
    steps = 0
    tool_schemas = tools_for_mode(mode)

    while steps < max_steps:
        steps += 1
        messages[:] = _trim_messages(messages)

        try:
            reply = provider.chat(messages, tools=tool_schemas)
        except BadToolCallError as exc:
            bad_tool_calls += 1
            _emit(
                events,
                on_event,
                {
                    "type": "error",
                    "provider": provider.name,
                    "message": str(exc),
                },
            )
            if bad_tool_calls >= bad_tool_call_limit:
                return False, str(exc), EscalationReason.BAD_TOOL_CALLS
            messages.append(
                {
                    "role": "user",
                    "content": f"Previous response had invalid tool JSON: {exc}. Try again.",
                }
            )
            continue
        except ProviderError as exc:
            msg = str(exc).lower()
            reason = (
                EscalationReason.TIMEOUT
                if "timeout" in msg or "timed out" in msg
                else EscalationReason.TESTS_FAILED
            )
            _emit(
                events,
                on_event,
                {"type": "error", "provider": provider.name, "message": str(exc)},
            )
            return False, str(exc), reason

        if not reply.tool_calls:
            parsed = extract_tool_calls_from_content(reply.content or "")
            if parsed:
                # Drop tools not allowed in this mode.
                allowed = {t["function"]["name"] for t in tool_schemas}
                parsed = [tc for tc in parsed if tc.name in allowed]
                if parsed:
                    reply = AssistantMessage(
                        content=leftover_assistant_text(reply.content, parsed),
                        tool_calls=parsed,
                        raw=reply.raw,
                    )

        if reply.content:
            _emit(
                events,
                on_event,
                {
                    "type": "assistant",
                    "provider": provider.name,
                    "content": reply.content,
                },
            )

        if not reply.tool_calls:
            no_tool_streak += 1
            messages.append(assistant_tool_message(reply))
            if mode == TaskMode.ASK:
                nudge = (
                    "STOP writing markdown. Use tools: list_dir, read_file, search, then "
                    "finish with the documentation answer in summary. Do not edit files."
                )
            else:
                nudge = (
                    "STOP writing markdown or ```json. Invoke tools via the tool API now: "
                    "write_file, set_test_command, run_tests, finish. "
                    "If there are no tests, create them. Finish only when tests pass."
                )
            messages.append({"role": "user", "content": nudge})
            if no_tool_streak >= bad_tool_call_limit:
                return (
                    False,
                    "model kept answering in chat instead of calling tools",
                    EscalationReason.BAD_TOOL_CALLS,
                )
            continue

        no_tool_streak = 0
        messages.append(assistant_tool_message(reply))

        for tc in reply.tool_calls:
            _emit(
                events,
                on_event,
                {
                    "type": "tool_call",
                    "provider": provider.name,
                    "name": tc.name,
                    "arguments": tc.arguments,
                },
            )
            result = tools.dispatch(tc.name, tc.arguments)
            _emit(
                events,
                on_event,
                {
                    "type": "tool_result",
                    "provider": provider.name,
                    "name": tc.name,
                    "ok": result.ok,
                    "content": result.content[:4000],
                    "tests_passed": result.tests_passed,
                    "finished": result.finished,
                },
            )
            messages.append(tool_result_message(tc.id, result.content))

            if result.finished and result.ok:
                return True, result.content, EscalationReason.NONE

            if (
                mode == TaskMode.AGENT
                and tc.name == "run_tests"
                and result.tests_passed is False
            ):
                failed_rounds = tools.test_rounds_failed - failed_at_start
                if failed_rounds >= max_rounds:
                    return (
                        False,
                        "local test rounds exhausted",
                        EscalationReason.TESTS_FAILED,
                    )

    return False, "max steps reached", EscalationReason.TESTS_FAILED


def run_agent(
    config: AgentConfig,
    *,
    local_provider: Provider | None = None,
    cloud_provider: Provider | None = None,
    on_event: EventCallback | None = None,
) -> AgentResult:
    project = config.project.resolve()
    if not project.is_dir():
        raise FileNotFoundError(f"project not found: {project}")

    mode = resolve_mode(config.task, config.mode)
    tools = ProjectTools(
        root=project,
        test_command=config.test_command,
        require_tests_to_finish=(mode == TaskMode.AGENT),
        allow_mutations=(mode == TaskMode.AGENT),
    )
    events: list[dict[str, Any]] = []

    _emit(
        events,
        on_event,
        {
            "type": "start",
            "project": str(project),
            "task": config.task,
            "test_command": tools.test_command,
            "mode": mode.value,
        },
    )

    escalated = False
    escalation_reason = EscalationReason.NONE
    success = False
    summary = ""
    active_provider = "local"

    def _result(
        *,
        success: bool,
        provider: str,
        summary: str,
        escalated: bool,
        reason: EscalationReason,
    ) -> AgentResult:
        return AgentResult(
            success=success,
            provider=provider,
            summary=summary,
            diff=tools.current_diff(),
            last_test_output=tools.last_test_output,
            escalated=escalated,
            escalation_reason=reason,
            mode=mode.value,
            events=events,
        )

    if config.cloud_only:
        provider = cloud_provider or make_openai_provider(config.openai_model)
        active_provider = provider.name
        _emit(
            events,
            on_event,
            {
                "type": "provider",
                "provider": provider.name,
                "reason": "cloud_only",
                "mode": mode.value,
            },
        )
        messages = _build_initial_messages(tools, config.task, mode)
        success, summary, escalation_reason = run_provider_loop(
            provider,
            tools,
            messages,
            mode=mode,
            max_rounds=config.max_cloud_rounds,
            max_steps=config.max_steps_per_round * config.max_cloud_rounds,
            bad_tool_call_limit=config.bad_tool_call_limit,
            events=events,
            on_event=on_event,
        )
        return _result(
            success=success,
            provider=active_provider,
            summary=summary,
            escalated=True,
            reason=EscalationReason.FORCED_CLOUD,
        )

    provider = local_provider or make_ollama_provider(
        resolve_local_model(config.local_model),
        base_url=ollama_openai_base_url(),
    )
    active_provider = provider.name
    _emit(
        events,
        on_event,
        {"type": "provider", "provider": provider.name, "mode": mode.value},
    )
    messages = _build_initial_messages(tools, config.task, mode)
    # Ask mode needs fewer steps; agent keeps previous budget.
    max_rounds = 1 if mode == TaskMode.ASK else config.max_local_rounds
    max_steps = (
        config.max_steps_per_round if mode == TaskMode.ASK else config.max_steps_per_round * max_rounds
    )
    success, summary, escalation_reason = run_provider_loop(
        provider,
        tools,
        messages,
        mode=mode,
        max_rounds=max_rounds,
        max_steps=max_steps,
        bad_tool_call_limit=config.bad_tool_call_limit,
        events=events,
        on_event=on_event,
    )

    if success:
        return _result(
            success=True,
            provider=active_provider,
            summary=summary,
            escalated=False,
            reason=EscalationReason.NONE,
        )

    if config.local_only:
        return _result(
            success=False,
            provider=active_provider,
            summary=summary or "local-only run failed",
            escalated=False,
            reason=escalation_reason,
        )

    escalated = True
    try:
        cloud = cloud_provider or make_openai_provider(config.openai_model)
    except ProviderError as exc:
        _emit(events, on_event, {"type": "error", "message": str(exc)})
        return _result(
            success=False,
            provider=active_provider,
            summary=f"escalation needed ({escalation_reason.value}) but cloud unavailable: {exc}",
            escalated=False,
            reason=escalation_reason,
        )

    active_provider = cloud.name
    _emit(
        events,
        on_event,
        {
            "type": "escalation",
            "provider": cloud.name,
            "reason": escalation_reason.value,
            "mode": mode.value,
        },
    )
    cloud_messages = _cloud_handoff_messages(tools, config.task, escalation_reason, mode)
    failed_before_cloud = tools.test_rounds_failed
    success, summary, _ = run_provider_loop(
        cloud,
        tools,
        cloud_messages,
        mode=mode,
        max_rounds=config.max_cloud_rounds,
        max_steps=config.max_steps_per_round * config.max_cloud_rounds,
        bad_tool_call_limit=config.bad_tool_call_limit,
        events=events,
        on_event=on_event,
        starting_failed_rounds=failed_before_cloud,
    )

    return _result(
        success=success,
        provider=active_provider,
        summary=summary,
        escalated=escalated,
        reason=escalation_reason,
    )


def build_test_command(override: str | None) -> list[str] | None:
    if override is None:
        return None
    return parse_test_command(override)
