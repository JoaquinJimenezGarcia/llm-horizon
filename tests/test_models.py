"""Ollama model listing, selection, and persistence."""

from __future__ import annotations

from fastapi.testclient import TestClient

import horizon.gui.server as server_mod
import horizon.hardware as hardware
from horizon.gui.server import create_app
from horizon.hardware import (
    match_installed_model,
    resolve_base_model,
    resolve_local_model,
    save_local_model,
    sort_ollama_models,
)


def test_sort_ollama_models_prefers_horizon_then_coder():
    names = sort_ollama_models(
        [
            "qwen3:8b",
            "qwen2.5-coder:14b",
            "horizon-coder",
            "qwen2.5-coder:14b",
        ]
    )
    assert names[0] == "horizon-coder"
    assert names[1] == "qwen2.5-coder:14b"
    assert names[2] == "qwen3:8b"


def test_match_installed_model_is_tag_insensitive():
    available = ["qwen2.5-coder:latest", "llama3:8b"]
    assert match_installed_model("qwen2.5-coder", available) == "qwen2.5-coder:latest"
    assert match_installed_model("missing", available) is None


def test_resolve_local_model_uses_saved_choice(tmp_path, monkeypatch):
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(hardware, "SETTINGS_JSON", settings)
    save_local_model("qwen3:8b")
    chosen = resolve_local_model(
        available=["horizon-coder", "qwen3:8b", "qwen2.5-coder:7b"],
    )
    assert chosen == "qwen3:8b"


def test_resolve_local_model_explicit_request_wins(tmp_path, monkeypatch):
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(hardware, "SETTINGS_JSON", settings)
    save_local_model("qwen3:8b")
    chosen = resolve_local_model(
        "qwen2.5-coder:7b",
        available=["qwen3:8b", "qwen2.5-coder:7b"],
    )
    assert chosen == "qwen2.5-coder:7b"


def test_resolve_local_model_falls_back_to_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "SETTINGS_JSON", tmp_path / "settings.json")
    chosen = resolve_local_model(
        available=["huihui_ai/qwen3-abliterated:14b", "llama3:8b"],
    )
    assert chosen == "huihui_ai/qwen3-abliterated:14b"


def test_resolve_base_model_falls_back_to_any_installed():
    chosen = resolve_base_model(
        "qwen2.5-coder:latest",
        available=["huihui_ai/qwen3-abliterated:latest", "llama3:8b"],
    )
    assert chosen == "huihui_ai/qwen3-abliterated:latest"


def test_models_api_lists_and_selects(tmp_path, monkeypatch):
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(hardware, "SETTINGS_JSON", settings)

    snapshot = {
        "ok": True,
        "host": "http://127.0.0.1:11434",
        "models": ["qwen3:8b", "qwen2.5-coder:7b"],
        "selected": "qwen3:8b",
        "error": None,
    }

    monkeypatch.setattr(server_mod, "ollama_models_status", lambda: dict(snapshot))
    client = TestClient(create_app())

    listed = client.get("/api/models")
    assert listed.status_code == 200
    data = listed.json()
    assert data["models"] == ["qwen3:8b", "qwen2.5-coder:7b"]

    selected = client.post("/api/models/select", json={"model": "qwen2.5-coder:7b"})
    assert selected.status_code == 200
    body = selected.json()
    assert body["ok"] is True
    assert body["selected"] == "qwen2.5-coder:7b"
    assert hardware.saved_local_model() == "qwen2.5-coder:7b"


def test_gui_includes_model_picker():
    client = TestClient(create_app())
    resp = client.get("/")
    assert resp.status_code == 200
    assert 'id="localModel"' in resp.text
    assert "/api/models" in resp.text
