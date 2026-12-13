"""Freeform quick-ask: reply-only LLM Q&A with no project and no tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from horizon.hardware import HORIZON_MODEL_NAME, ollama_host
from horizon.providers import (
    Provider,
    ProviderError,
    make_ollama_provider,
    make_openai_provider,
)

QUICK_ASK_SYSTEM_PROMPT = """You are Horizon Quick Ask — a helpful assistant for short questions.

Rules:
1. Answer clearly and directly in plain language.
2. Do NOT edit files, run commands, or claim to modify any project.
3. Do NOT invent tool calls or ask the user to paste tool JSON.
4. Keep answers focused; use short examples only when they help.
5. If you are unsure, say so briefly.
"""


@dataclass
class QuickAskResult:
    success: bool
    answer: str
    provider: str
    escalated: bool = False


def _ollama_base_url() -> str:
    host = ollama_host().rstrip("/")
    if host.endswith("/v1"):
        return host
    return f"{host}/v1"


def _chat_once(provider: Provider, question: str) -> str:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": QUICK_ASK_SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    reply = provider.chat(messages, tools=None)
    text = (reply.content or "").strip()
    if not text:
        raise ProviderError(f"{provider.name} returned an empty reply")
    return text


def quick_ask(
    question: str,
    *,
    local_model: str = HORIZON_MODEL_NAME,
    local_only: bool = False,
    cloud_only: bool = False,
    local_provider: Provider | None = None,
    cloud_provider: Provider | None = None,
) -> QuickAskResult:
    """
    Ask a general question with no project root and no mutating tools.

    Tries the local Ollama model first (unless cloud_only), then optionally
    falls back to OpenAI when the local call fails and local_only is False.
    """
    text = (question or "").strip()
    if not text:
        return QuickAskResult(
            success=False,
            answer="Ask a non-empty question.",
            provider="none",
        )

    if local_only and cloud_only:
        return QuickAskResult(
            success=False,
            answer="Choose either local_only or cloud_only, not both.",
            provider="none",
        )

    if cloud_only:
        try:
            provider = cloud_provider or make_openai_provider()
            answer = _chat_once(provider, text)
            return QuickAskResult(
                success=True,
                answer=answer,
                provider=provider.name,
                escalated=True,
            )
        except ProviderError as exc:
            return QuickAskResult(
                success=False,
                answer=str(exc),
                provider="cloud",
                escalated=True,
            )

    local = local_provider or make_ollama_provider(
        local_model,
        base_url=_ollama_base_url(),
    )
    try:
        answer = _chat_once(local, text)
        return QuickAskResult(
            success=True,
            answer=answer,
            provider=local.name,
            escalated=False,
        )
    except ProviderError as local_exc:
        if local_only:
            return QuickAskResult(
                success=False,
                answer=str(local_exc),
                provider=local.name,
                escalated=False,
            )
        try:
            cloud = cloud_provider or make_openai_provider()
        except ProviderError as cloud_exc:
            return QuickAskResult(
                success=False,
                answer=(
                    f"local failed ({local_exc}); "
                    f"cloud unavailable ({cloud_exc})"
                ),
                provider=local.name,
                escalated=False,
            )
        try:
            answer = _chat_once(cloud, text)
            return QuickAskResult(
                success=True,
                answer=answer,
                provider=cloud.name,
                escalated=True,
            )
        except ProviderError as cloud_exc:
            return QuickAskResult(
                success=False,
                answer=(
                    f"local failed ({local_exc}); "
                    f"cloud failed ({cloud_exc})"
                ),
                provider=cloud.name,
                escalated=True,
            )
