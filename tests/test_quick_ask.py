"""Freeform quick-ask (no project, no tools)."""

from __future__ import annotations

from horizon.providers import AssistantMessage, ProviderError, ScriptedProvider
from horizon.quick_ask import QUICK_ASK_SYSTEM_PROMPT, QuickAskResult, quick_ask


def test_quick_ask_empty_question():
    result = quick_ask("   ")
    assert result.success is False
    assert result.provider == "none"
    assert "non-empty" in result.answer.lower()


def test_quick_ask_local_success():
    local = ScriptedProvider(
        [AssistantMessage(content="Paris is the capital of France.", tool_calls=[])],
        name="local",
    )
    result = quick_ask(
        "What is the capital of France?",
        local_provider=local,
        local_only=True,
    )
    assert result.success is True
    assert result.provider == "local"
    assert result.escalated is False
    assert "Paris" in result.answer


def test_quick_ask_rejects_local_and_cloud_flags():
    result = quick_ask("hi", local_only=True, cloud_only=True)
    assert result.success is False
    assert "either" in result.answer.lower()


def test_quick_ask_escalates_when_local_fails():
    class FailingLocal(ScriptedProvider):
        def chat(self, messages, *, tools=None):
            raise ProviderError("ollama down")

    local = FailingLocal([], name="local")
    cloud = ScriptedProvider(
        [AssistantMessage(content="Cloud answer.", tool_calls=[])],
        name="cloud",
    )
    result = quick_ask(
        "hello",
        local_provider=local,
        cloud_provider=cloud,
    )
    assert result.success is True
    assert result.provider == "cloud"
    assert result.escalated is True
    assert "Cloud answer" in result.answer


def test_quick_ask_local_only_does_not_escalate():
    class FailingLocal(ScriptedProvider):
        def chat(self, messages, *, tools=None):
            raise ProviderError("ollama down")

    local = FailingLocal([], name="local")
    result = quick_ask(
        "hello",
        local_provider=local,
        local_only=True,
        cloud_provider=ScriptedProvider(
            [AssistantMessage(content="should not run", tool_calls=[])],
            name="cloud",
        ),
    )
    assert result.success is False
    assert result.escalated is False
    assert "ollama down" in result.answer


def test_quick_ask_cloud_only():
    cloud = ScriptedProvider(
        [AssistantMessage(content="From cloud.", tool_calls=[])],
        name="cloud",
    )
    result = quick_ask(
        "ping",
        cloud_only=True,
        cloud_provider=cloud,
        local_provider=ScriptedProvider(
            [AssistantMessage(content="local", tool_calls=[])],
            name="local",
        ),
    )
    assert result.success is True
    assert result.provider == "cloud"
    assert result.escalated is True
    assert "From cloud" in result.answer


def test_quick_ask_sends_system_prompt_without_tools():
    seen: dict = {}

    class Capturing(ScriptedProvider):
        def chat(self, messages, *, tools=None):
            seen["messages"] = messages
            seen["tools"] = tools
            return AssistantMessage(content="ok", tool_calls=[])

    provider = Capturing([], name="local")
    result = quick_ask("Explain recursion briefly", local_provider=provider, local_only=True)
    assert isinstance(result, QuickAskResult)
    assert result.success is True
    assert seen["tools"] is None
    assert seen["messages"][0]["role"] == "system"
    assert seen["messages"][0]["content"] == QUICK_ASK_SYSTEM_PROMPT
    assert seen["messages"][1]["role"] == "user"
    assert "recursion" in seen["messages"][1]["content"].lower()
    assert "Do NOT edit files" in QUICK_ASK_SYSTEM_PROMPT


def test_quick_ask_empty_model_reply_is_failure():
    local = ScriptedProvider(
        [AssistantMessage(content="   ", tool_calls=[])],
        name="local",
    )
    result = quick_ask("hi", local_provider=local, local_only=True)
    assert result.success is False
    assert "empty" in result.answer.lower()
