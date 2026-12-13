"""macOS Dock + menu-bar desktop shell for Horizon."""

from __future__ import annotations

__all__ = ["run_macos_app"]


def run_macos_app(*, host: str = "127.0.0.1", port: int = 8765) -> None:
    from horizon.macos.app import run_macos_app as _run

    _run(host=host, port=port)
