"""LLM providers (Ollama local + OpenAI cloud) sharing one tool schema."""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from horizon.tools import TOOL_SCHEMAS

KNOWN_TOOL_NAMES = {spec["function"]["name"] for spec in TOOL_SCHEMAS}

_TOOL_CALL_BLOCK = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
_FENCE_BLOCK = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```")


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class AssistantMessage:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None


class ProviderError(Exception):
    """Raised when a provider call fails or returns unusable output."""


class BadToolCallError(ProviderError):
    """Raised when tool call JSON cannot be parsed."""


class Provider(ABC):
    name: str

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AssistantMessage:
        raise NotImplementedError


def _parse_tool_arguments(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    text = raw.strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BadToolCallError(f"unparseable tool arguments: {text[:200]}") from exc
    if not isinstance(data, dict):
        raise BadToolCallError("tool arguments must be a JSON object")
    return data


def _iter_balanced_json_objects(text: str) -> list[str]:
    """Return top-level `{...}` slices with string-aware brace matching."""
    objects: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        esc = False
        start = i
        j = i
        while j < n:
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        objects.append(text[start : j + 1])
                        i = j + 1
                        break
            j += 1
        else:
            break
    return objects


def _tool_call_from_dict(data: dict[str, Any], call_id: str) -> ToolCall | None:
    name = data.get("name")
    if not isinstance(name, str) or name not in KNOWN_TOOL_NAMES:
        return None
    args = data.get("arguments", data.get("parameters", {}))
    if args is None:
        args = {}
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    return ToolCall(id=call_id, name=name, arguments=args)


def _unescape_json_string(raw: str) -> str:
    try:
        return json.loads(f'"{raw}"')
    except json.JSONDecodeError:
        return (
            raw.replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\r", "\r")
            .replace('\\"', '"')
            .replace("\\\\", "\\")
        )


def _loose_write_file_call(text: str, call_id: str) -> ToolCall | None:
    """
    Recover write_file when the model emits invalid JSON (e.g. raw quotes in code).

    Common pattern: arguments ordered as content then path, with an unescaped
    quote inside content. We locate path cleanly, then take content up to `", "path"`.
    """
    if "write_file" not in text:
        return None
    path_match = re.search(r'"path"\s*:\s*"((?:\\.|[^"\\])*)"', text)
    if not path_match:
        return None
    path = _unescape_json_string(path_match.group(1))

    content_match = re.search(r'"content"\s*:\s*"', text)
    if not content_match:
        return None
    start = content_match.end()

    # Prefer terminating at the sibling "path" field (works when content is broken).
    term = re.search(r'",\s*"path"\s*:', text[start:])
    if term:
        raw = text[start : start + term.start()]
        return ToolCall(
            id=call_id,
            name="write_file",
            arguments={"path": path, "content": _unescape_json_string(raw)},
        )

    # Proper JSON string scan when content is well-escaped.
    out: list[str] = []
    i = start
    while i < len(text):
        c = text[i]
        if c == "\\" and i + 1 < len(text):
            out.append(text[i : i + 2])
            i += 2
            continue
        if c == '"':
            return ToolCall(
                id=call_id,
                name="write_file",
                arguments={
                    "path": path,
                    "content": _unescape_json_string("".join(out)),
                },
            )
        out.append(c)
        i += 1
    return None


def extract_tool_calls_from_content(content: str | None) -> list[ToolCall]:
    """
    Parse tool calls embedded in assistant text.

    Handles Qwen <tool_call> tags, markdown ```json fences, and bare JSON
    objects like {"name":"write_file","arguments":{...}} even when nested
    braces appear inside file contents. Falls back to a loose write_file
    extractor when the model emits invalid JSON.
    """
    if not content:
        return []

    calls: list[ToolCall] = []
    seen: set[str] = set()

    def _add(tc: ToolCall | None) -> None:
        if tc is None:
            return
        key = f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True)}"
        if key in seen:
            return
        seen.add(key)
        calls.append(tc)

    for i, match in enumerate(_TOOL_CALL_BLOCK.finditer(content)):
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            _add(_tool_call_from_dict(data, f"tag_{i}"))

    # Prefer fenced JSON blocks (common when the model "documents" tools in markdown).
    for i, match in enumerate(_FENCE_BLOCK.finditer(content)):
        block = match.group(1).strip()
        if not block.startswith("{"):
            continue
        parsed_any = False
        for j, obj in enumerate(_iter_balanced_json_objects(block)):
            try:
                data = json.loads(obj)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                before = len(calls)
                _add(_tool_call_from_dict(data, f"fence_{i}_{j}"))
                parsed_any = parsed_any or len(calls) > before
        if not parsed_any and "write_file" in block:
            _add(_loose_write_file_call(block, f"fence_loose_{i}"))

    # Fall back to scanning the whole message for tool-shaped JSON objects.
    if not calls:
        for i, obj in enumerate(_iter_balanced_json_objects(content)):
            try:
                data = json.loads(obj)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                _add(_tool_call_from_dict(data, f"inline_{i}"))

    if not calls and "write_file" in content:
        _add(_loose_write_file_call(content, "loose_write"))

    return calls


def leftover_assistant_text(content: str | None, tool_calls: list[ToolCall]) -> str | None:
    """Short prose left after stripping tool-call JSON / fences, for the UI."""
    if not content:
        return None
    if not tool_calls:
        text = content.strip()
        # Hide giant invalid tool-shaped dumps from the UI.
        if '"name"' in text and any(n in text for n in KNOWN_TOOL_NAMES):
            return "model pasted a tool call that could not be parsed; retrying with tools."
        if len(text) > 600:
            text = text[:600] + "…"
        return text or None

    cleaned = content
    cleaned = _TOOL_CALL_BLOCK.sub("", cleaned)
    cleaned = _FENCE_BLOCK.sub("", cleaned)
    for obj in _iter_balanced_json_objects(content):
        try:
            data = json.loads(obj)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and data.get("name") in KNOWN_TOOL_NAMES:
            cleaned = cleaned.replace(obj, "")
    # Drop leftover markdown noise.
    cleaned = re.sub(r"^#+\s.*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) > 600:
        cleaned = cleaned[:600] + "…"
    return cleaned or None


class OpenAICompatibleProvider(Provider):
    """OpenAI SDK against either api.openai.com or an Ollama OpenAI-compatible server."""

    def __init__(
        self,
        *,
        name: str,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout: float = 120.0,
        force_tools: bool = False,
    ) -> None:
        self.name = name
        self.model = model
        self.force_tools = force_tools
        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AssistantMessage:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if tools is not None:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "required" if self.force_tools else "auto"

        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            # Some local servers reject tool_choice=required; retry with auto.
            if self.force_tools and tools is not None and "tool_choice" in str(exc).lower():
                kwargs["tool_choice"] = "auto"
                try:
                    response = self.client.chat.completions.create(**kwargs)
                except Exception as retry_exc:  # noqa: BLE001
                    raise ProviderError(f"{self.name} request failed: {retry_exc}") from retry_exc
            else:
                raise ProviderError(f"{self.name} request failed: {exc}") from exc

        if not response.choices:
            raise ProviderError(f"{self.name} returned no choices")

        message = response.choices[0].message
        tool_calls: list[ToolCall] = []
        for tc in message.tool_calls or []:
            try:
                args = _parse_tool_arguments(tc.function.arguments)
            except BadToolCallError:
                raise
            tool_calls.append(
                ToolCall(
                    id=tc.id or f"call_{len(tool_calls)}",
                    name=tc.function.name,
                    arguments=args,
                )
            )

        if not tool_calls and message.content:
            tool_calls = extract_tool_calls_from_content(message.content)
            if tool_calls:
                return AssistantMessage(
                    content=leftover_assistant_text(message.content, tool_calls),
                    tool_calls=tool_calls,
                    raw=message,
                )

        return AssistantMessage(
            content=message.content,
            tool_calls=tool_calls,
            raw=message,
        )


def make_ollama_provider(
    model: str = "horizon-coder",
    *,
    base_url: str = "http://127.0.0.1:11434/v1",
    timeout: float = 180.0,
) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name="local",
        model=model,
        api_key="ollama",
        base_url=base_url,
        timeout=timeout,
        force_tools=True,
    )


def make_openai_provider(
    model: str | None = None,
    *,
    api_key: str | None = None,
    timeout: float = 180.0,
) -> OpenAICompatibleProvider:
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ProviderError(
            "OPENAI_API_KEY is not set; cloud fallback requires an OpenAI API key"
        )
    return OpenAICompatibleProvider(
        name="cloud",
        model=model or os.environ.get("OPENAI_MODEL", "gpt-4.1"),
        api_key=key,
        timeout=timeout,
        force_tools=False,
    )


class ScriptedProvider(Provider):
    """Deterministic provider for tests: yields a fixed sequence of assistant turns."""

    def __init__(self, turns: list[AssistantMessage], name: str = "scripted") -> None:
        self.name = name
        self._turns = list(turns)
        self._index = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AssistantMessage:
        del messages, tools
        if self._index >= len(self._turns):
            raise ProviderError("scripted provider exhausted")
        turn = self._turns[self._index]
        self._index += 1
        return turn


def tool_result_message(tool_call_id: str, content: str) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": content,
    }


def assistant_tool_message(message: AssistantMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "role": "assistant",
        "content": message.content or "",
    }
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments),
                },
            }
            for tc in message.tool_calls
        ]
    return payload


DEFAULT_TOOLS = TOOL_SCHEMAS
