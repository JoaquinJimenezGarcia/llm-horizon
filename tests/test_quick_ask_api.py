"""HTTP API for freeform quick-ask."""

from __future__ import annotations

from fastapi.testclient import TestClient

from horizon.gui.server import create_app
from horizon.providers import AssistantMessage, ScriptedProvider
import horizon.gui.server as server_mod


def test_quick_ask_endpoint(monkeypatch):
    local = ScriptedProvider(
        [AssistantMessage(content="42", tool_calls=[])],
        name="local",
    )

    def fake_quick_ask(question, **kwargs):
        from horizon.quick_ask import quick_ask as real

        return real(question, local_provider=local, local_only=True)

    monkeypatch.setattr(server_mod, "quick_ask", fake_quick_ask)
    client = TestClient(create_app())
    resp = client.post("/api/quick-ask", json={"question": "What is 6*7?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["answer"] == "42"
    assert data["provider"] == "local"


def test_quick_ask_endpoint_rejects_both_flags():
    client = TestClient(create_app())
    resp = client.post(
        "/api/quick-ask",
        json={"question": "hi", "local_only": True, "cloud": True},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is False
    assert "either" in data["answer"].lower()
