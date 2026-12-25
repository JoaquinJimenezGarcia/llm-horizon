"""Horizon command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from horizon.agent import AgentConfig, build_test_command, run_agent
from horizon.hardware import (
    HORIZON_MODEL_NAME,
    create_ollama_model,
    ollama_host,
    ollama_models_status,
    probe_hardware,
    render_modelfile,
    resolve_base_model,
    resolve_local_model,
    save_local_model,
)

app = typer.Typer(
    name="horizon",
    help="Local coding agent with OpenAI cloud fallback.",
    add_completion=False,
    invoke_without_command=False,
)
console = Console()


@app.command("setup")
def setup(
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the Modelfile without calling Ollama.",
    ),
    base_model: str = typer.Option(
        "qwen2.5-coder:latest",
        "--base-model",
        help="Ollama base model to customize.",
    ),
) -> None:
    """Probe local accelerator memory and create the tuned horizon-coder model."""
    host = ollama_host()
    resolved_base = base_model
    try:
        resolved_base = resolve_base_model(base_model, host=host)
    except RuntimeError as exc:
        if not dry_run:
            console.print(f"[red]Setup failed:[/red] {exc}")
            raise typer.Exit(1) from exc
        console.print(f"[yellow]Ollama unreachable ({exc}); dry-run keeps {base_model!r}[/yellow]")
    if resolved_base != base_model:
        console.print(
            f"[yellow]Base model {base_model!r} not installed; "
            f"using {resolved_base!r} from {host}[/yellow]"
        )

    try:
        profile = probe_hardware(
            base_model=resolved_base,
            model_name=HORIZON_MODEL_NAME,
        )
    except RuntimeError as exc:
        console.print(f"[red]Setup failed:[/red] {exc}")
        raise typer.Exit(1) from exc

    mem = profile.memory_label
    console.print(
        Panel.fit(
            f"Ollama: {host}\n"
            f"Accelerator: {profile.accelerator} ({profile.gpu_name})\n"
            f"{mem} free: {profile.vram_free_mib:.0f} / {profile.vram_total_mib:.0f} MiB\n"
            f"num_ctx: {profile.num_ctx}\n"
            f"num_gpu: {profile.num_gpu}\n"
            f"model: {profile.model_name} (from {profile.base_model})",
            title="Hardware profile",
        )
    )
    if profile.warning:
        console.print(f"[yellow]{profile.warning}[/yellow]")

    modelfile = render_modelfile(profile)
    if dry_run:
        console.print(Syntax(modelfile, "dockerfile", theme="monokai"))
        console.print("[dim]Dry run — Ollama was not called.[/dim]")
        return

    try:
        create_ollama_model(profile, dry_run=False)
    except RuntimeError as exc:
        console.print(f"[red]ollama create failed:[/red] {exc}")
        raise typer.Exit(1) from exc

    console.print(f"[green]Created Ollama model[/green] {profile.model_name}")
    console.print(f"Profile saved to ~/.horizon/hardware.json")
    console.print(f"Default local model set to {profile.model_name}")


def _resolve_cli_model(local_model: Optional[str]) -> str:
    chosen = resolve_local_model(local_model)
    if local_model and local_model.strip():
        save_local_model(chosen)
    return chosen


@app.command("models")
def models(
    use: Optional[str] = typer.Option(
        None,
        "--use",
        help="Save this Ollama model as the default for run/ask/GUI.",
    ),
) -> None:
    """List models on the local Ollama instance and optionally pick one."""
    status = ollama_models_status()
    host = status["host"]
    if not status["ok"]:
        console.print(f"[red]Ollama is not reachable at {host}[/red]")
        console.print(status.get("error") or "")
        raise typer.Exit(1)

    names: list[str] = list(status["models"])
    if not names:
        console.print(f"[yellow]No models installed on {host}.[/yellow]")
        console.print("Pull one with: ollama pull qwen2.5-coder")
        raise typer.Exit(1)

    if use:
        wanted = use.strip()
        matched = next((name for name in names if name == wanted), None)
        if matched is None:
            matched = next(
                (name for name in names if name.startswith(f"{wanted}:") or wanted.startswith(f"{name}:")),
                None,
            )
        if matched is None:
            console.print(f"[red]Model {wanted!r} is not installed on {host}.[/red]")
            console.print("Available: " + ", ".join(names))
            raise typer.Exit(1)
        save_local_model(matched)
        console.print(f"[green]Default local model:[/green] {matched}")
        return

    selected = status["selected"]
    console.print(f"Ollama: {host}")
    console.print(f"Selected: [cyan]{selected}[/cyan]")
    for name in names:
        mark = "*" if name == selected else " "
        console.print(f" {mark} {name}")
    console.print("Choose with: horizon models --use <name>")


@app.command("run")
def run(
    task: str = typer.Argument(..., help="Coding task for the agent."),
    project: Path = typer.Option(
        Path("."),
        "--project",
        "-p",
        help="Project directory to edit.",
        exists=True,
        file_okay=False,
        dir_okay=True,
        resolve_path=True,
    ),
    test: Optional[str] = typer.Option(
        None,
        "--test",
        help='Override test command, e.g. "pytest -q".',
    ),
    max_local: int = typer.Option(
        3,
        "--max-local",
        help="Local edit-and-test rounds before cloud escalation.",
    ),
    local_only: bool = typer.Option(
        False,
        "--local-only",
        help="Never escalate to OpenAI.",
    ),
    cloud: bool = typer.Option(
        False,
        "--cloud",
        help="Skip local model and use OpenAI only.",
    ),
    local_model: Optional[str] = typer.Option(
        None,
        "--local-model",
        help="Ollama model name for the local phase (default: saved choice or first available).",
    ),
    mode: str = typer.Option(
        "auto",
        "--mode",
        help="auto | agent (edit+tests) | ask (docs/read-only, no edits or tests).",
    ),
) -> None:
    """Run the agent on a project."""
    if local_only and cloud:
        console.print("[red]Choose either --local-only or --cloud, not both.[/red]")
        raise typer.Exit(2)
    if mode not in {"auto", "agent", "ask"}:
        console.print("[red]--mode must be auto, agent, or ask.[/red]")
        raise typer.Exit(2)

    def on_event(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            console.print(
                f"[cyan]mode[/cyan] {event.get('mode')}  "
                f"[dim]project={event.get('project')}[/dim]"
            )
        elif etype == "provider":
            console.print(f"[cyan]provider[/cyan] {event.get('provider')}")
        elif etype == "escalation":
            console.print(
                f"[magenta]escalating to {event.get('provider')}[/magenta] "
                f"({event.get('reason')})"
            )
        elif etype == "tool_call":
            console.print(f"  [blue]→ {event.get('name')}[/blue]")
        elif etype == "tool_result":
            ok = event.get("ok")
            mark = "ok" if ok else "err"
            color = "green" if ok else "red"
            preview = (event.get("content") or "").splitlines()[:3]
            console.print(f"  [{color}]← {event.get('name')} [{mark}][/{color}]")
            for line in preview:
                console.print(f"    [dim]{line[:120]}[/dim]")
        elif etype == "assistant":
            text = (event.get("content") or "").strip()
            if text:
                console.print(Panel(text[:800], title=f"{event.get('provider')} assistant"))
        elif etype == "error":
            console.print(f"[red]error:[/red] {event.get('message')}")

    config = AgentConfig(
        project=project,
        task=task,
        test_command=build_test_command(test),
        max_local_rounds=max_local,
        local_only=local_only,
        cloud_only=cloud,
        local_model=_resolve_cli_model(local_model),
        mode=mode,
    )

    try:
        result = run_agent(config, on_event=on_event)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Agent failed:[/red] {exc}")
        raise typer.Exit(1) from exc

    console.print()
    if result.success:
        console.print(f"[green]Success[/green] via {result.provider}: {result.summary}")
    else:
        console.print(f"[red]Failed[/red] via {result.provider}: {result.summary}")
        if result.escalation_reason.value != "none":
            console.print(f"Escalation reason: {result.escalation_reason.value}")

    if result.last_test_output:
        console.print(Panel(result.last_test_output[:2000], title="Last test output"))

    console.print(Panel(result.diff[:4000] or "(no diff)", title="Diff"))
    raise typer.Exit(0 if result.success else 1)


@app.command("ask")
def ask(
    question: str = typer.Argument(..., help="General question (no project required)."),
    local_only: bool = typer.Option(
        False,
        "--local-only",
        help="Never escalate to OpenAI.",
    ),
    cloud: bool = typer.Option(
        False,
        "--cloud",
        help="Skip local model and use OpenAI only.",
    ),
    local_model: Optional[str] = typer.Option(
        None,
        "--local-model",
        help="Ollama model name for the local phase (default: saved choice or first available).",
    ),
) -> None:
    """Quick ask: reply-only Q&A with no project and no file edits."""
    if local_only and cloud:
        console.print("[red]Choose either --local-only or --cloud, not both.[/red]")
        raise typer.Exit(2)

    from horizon.quick_ask import quick_ask

    result = quick_ask(
        question,
        local_model=_resolve_cli_model(local_model),
        local_only=local_only,
        cloud_only=cloud,
    )
    if result.success:
        title = f"Quick ask ({result.provider}"
        if result.escalated:
            title += ", escalated"
        title += ")"
        console.print(Panel(result.answer, title=title))
        raise typer.Exit(0)

    console.print(f"[red]Quick ask failed[/red] ({result.provider}): {result.answer}")
    raise typer.Exit(1)


@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
    open_window: bool = typer.Option(
        True,
        "--window/--no-window",
        help="Open a native WebView window when possible (WebKit on macOS).",
    ),
) -> None:
    """Start the local GUI control panel."""
    from horizon.gui.server import run_server

    run_server(host=host, port=port, open_window=open_window)


@app.command("app")
def desktop_app(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
) -> None:
    """Launch the macOS Dock + menu-bar app (GUI + quick ask)."""
    import sys

    if sys.platform != "darwin":
        console.print("[red]horizon app is only supported on macOS.[/red]")
        raise typer.Exit(2)

    from horizon.macos.app import run_macos_app

    run_macos_app(host=host, port=port)


if __name__ == "__main__":
    app()
