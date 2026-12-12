# Horizon

Local coding agent that edits a project, proves the change with tests, and escalates to OpenAI only when the local model cannot get the tests passing.

## Hardware

Horizon is tuned for an RTX 3060 Ti 8 GB (and similar cards). It creates an Ollama model `horizon-coder` from `qwen2.5-coder:latest` with every layer on the GPU and a context window chosen from free VRAM:

| Free VRAM | Context |
|-----------|---------|
| ≥ 6.5 GB  | 16384   |
| ≥ 5.2 GB  | 8192    |
| less      | 4096 (close other GPU apps) |

Larger local installs such as `qwen3-coder:30b` exceed 8 GB VRAM and are not used.

## Setup

```powershell
# Install Horizon
uv sync --extra dev

# Start Ollama with GPU-friendly env vars (if not already running)
.\scripts\start-ollama.ps1

# Create the tuned local model from free VRAM
uv run horizon setup

# Preview the Modelfile without calling Ollama
uv run horizon setup --dry-run
```

Set your OpenAI key for cloud fallback (never written to disk by Horizon):

```powershell
$env:OPENAI_API_KEY = "sk-..."
# optional:
$env:OPENAI_MODEL = "gpt-4.1"
```

## Usage

### Terminal

```powershell
uv run horizon run "add retry with backoff" --project C:\path\to\app
```

Useful flags:

- `--mode auto|agent|ask` — `agent` edits code and requires tests; `ask` is docs/read-only (no edits, no tests); `auto` detects from the prompt (e.g. “how to run” → ask)
- `--test "pytest -q"` — override auto-detected test command
- `--max-local 3` — local edit-and-test rounds before escalation
- `--local-only` — never call OpenAI
- `--cloud` — skip local and use OpenAI only

Examples:

```powershell
# Coding task (creates/edits files, must pass tests)
uv run horizon run "Create a Go API that returns Hello name" --project C:\path\to\empty --mode agent

# Documentation only (no file changes, no tests)
uv run horizon run "return the documentation about how to run it" --project C:\path\to\app --mode ask
```

### GUI control panel

```powershell
uv run horizon serve
```

Opens a small local window (chat, tool log, diff) on `127.0.0.1`. If WebView2 is missing, the URL is printed so you can open it in a browser.

## How it works

1. Detect the project's test command (`pytest`, `npm test`, `cargo test`, `go test ./...`, or `dotnet test`).
2. Run a tool loop on `horizon-coder` via Ollama (`list_dir`, `read_file`, `search`, `edit_file`, `write_file`, `run_tests`, `finish`).
3. After three failed test rounds (or repeated bad tool calls / timeouts), hand off the task, current diff, and last failure to OpenAI with the same tools.
4. `finish` is accepted only after the most recent `run_tests` exited 0.

There is no general shell. Paths stay inside the project root; writes to `.env`, key files, and `*.pem` are refused.
