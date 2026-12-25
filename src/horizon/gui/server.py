"""FastAPI server + optional WebView window for Horizon."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from horizon.agent import AgentConfig, build_test_command, run_agent
from horizon.hardware import (
    match_installed_model,
    ollama_models_status,
    resolve_local_model,
    save_local_model,
)
from horizon.quick_ask import quick_ask

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RunRequest(BaseModel):
    task: str
    project: str = "."
    test: str | None = None
    max_local: int = 3
    local_only: bool = False
    cloud: bool = False
    local_model: str | None = None
    mode: str = "auto"


class QuickAskRequest(BaseModel):
    question: str
    local_only: bool = False
    cloud: bool = False
    local_model: str | None = None


class SelectModelRequest(BaseModel):
    model: str


def create_app() -> FastAPI:
    app = FastAPI(title="Horizon", version="0.1.0")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/models")
    async def api_models() -> dict[str, Any]:
        return await asyncio.to_thread(ollama_models_status)

    @app.post("/api/models/select")
    async def api_select_model(req: SelectModelRequest) -> dict[str, Any]:
        wanted = (req.model or "").strip()
        if not wanted:
            return {"ok": False, "error": "model name is empty", "selected": None}

        def worker() -> dict[str, Any]:
            status = ollama_models_status()
            if status["ok"]:
                matched = match_installed_model(wanted, status["models"])
                if matched is None:
                    return {
                        "ok": False,
                        "error": f"model {wanted!r} is not installed",
                        "selected": status["selected"],
                        "models": status["models"],
                        "host": status["host"],
                    }
                selected = save_local_model(matched)
            else:
                selected = save_local_model(wanted)
            status = ollama_models_status()
            status["selected"] = selected
            return status

        return await asyncio.to_thread(worker)

    @app.post("/api/quick-ask")
    async def api_quick_ask(req: QuickAskRequest) -> dict[str, Any]:
        if req.local_only and req.cloud:
            return {
                "success": False,
                "answer": "Choose either local_only or cloud, not both.",
                "provider": "none",
                "escalated": False,
            }

        def worker() -> dict[str, Any]:
            if req.local_model:
                save_local_model(req.local_model)
            result = quick_ask(
                req.question,
                local_model=req.local_model,
                local_only=req.local_only,
                cloud_only=req.cloud,
            )
            return {
                "success": result.success,
                "answer": result.answer,
                "provider": result.provider,
                "escalated": result.escalated,
            }

        return await asyncio.to_thread(worker)

    @app.websocket("/ws/run")
    async def ws_run(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            payload = await websocket.receive_json()
            req = RunRequest.model_validate(payload)
        except Exception as exc:  # noqa: BLE001
            await websocket.send_json({"type": "error", "message": f"invalid request: {exc}"})
            await websocket.close()
            return

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def on_event(event: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def worker() -> None:
            try:
                if req.local_model:
                    save_local_model(req.local_model)
                config = AgentConfig(
                    project=Path(req.project),
                    task=req.task,
                    test_command=build_test_command(req.test),
                    max_local_rounds=req.max_local,
                    local_only=req.local_only,
                    cloud_only=req.cloud,
                    local_model=req.local_model or resolve_local_model(),
                    mode=req.mode or "auto",
                )
                result = run_agent(config, on_event=on_event)
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {
                        "type": "done",
                        "success": result.success,
                        "provider": result.provider,
                        "summary": result.summary,
                        "mode": result.mode,
                        "diff": result.diff,
                        "last_test_output": result.last_test_output,
                        "escalated": result.escalated,
                        "escalation_reason": result.escalation_reason.value,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {"type": "error", "message": str(exc)},
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                await websocket.send_json(item)
        except WebSocketDisconnect:
            return
        finally:
            try:
                await websocket.close()
            except Exception:  # noqa: BLE001
                pass

    return app


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_window: bool = True,
) -> None:
    app = create_app()
    url = f"http://{host}:{port}"

    def start_uvicorn() -> None:
        uvicorn.run(app, host=host, port=port, log_level="info")

    if open_window:
        server_thread = threading.Thread(target=start_uvicorn, daemon=True)
        server_thread.start()
        # Wait briefly for bind
        import time

        time.sleep(0.8)
        try:
            import webview

            webview.create_window("Horizon", url, width=1100, height=780)
            webview.start()
            return
        except Exception as exc:  # noqa: BLE001
            print(f"Native WebView unavailable ({exc}). Open {url} in your browser.")
            # Fall through to blocking serve so the URL keeps working.
            try:
                while server_thread.is_alive():
                    time.sleep(1)
            except KeyboardInterrupt:
                return

    print(f"Horizon GUI at {url}")
    uvicorn.run(app, host=host, port=port, log_level="info")
