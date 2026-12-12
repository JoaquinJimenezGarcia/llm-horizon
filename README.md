# Horizon

Local coding agent that edits a project, proves the change with tests, and escalates to OpenAI only when the local model cannot get the tests passing.

## Hardware

Horizon tunes an Ollama model `horizon-coder` from `qwen2.5-coder:latest` with every layer on the local accelerator and a context window chosen from free memory:

| Free memory | Context |
|-------------|---------|
| ≥ 6.5 GB    | 16384   |
| ≥ 5.2 GB    | 8192    |
| less        | 4096 (close other apps) |

Supported accelerators:

- **Apple Silicon (M-series)** — Metal + unified memory (no discrete GPU required)
- **NVIDIA** — CUDA via `nvidia-smi` (Windows/Linux discrete cards, e.g. RTX 3060 Ti 8 GB)

Larger local installs such as `qwen3-coder:30b` need more than ~8 GB free and are not selected by default.

## Setup

### macOS (Apple Silicon)

```bash
# Install Horizon
uv sync --extra dev

# Ensure Ollama is up (native binary, or Docker Compose / container)
chmod +x ./scripts/start-ollama.sh
./scripts/start-ollama.sh

# Create the tuned local model from free unified memory
uv run horizon setup

# Preview the Modelfile without calling Ollama
uv run horizon setup --dry-run
```

#### Docker Compose Ollama

If Ollama runs in Docker (for example `~/ollama/docker-compose.yaml` with a service named `ollama` on port `11434`), the start script detects it automatically:

```bash
# Optional overrides:
export OLLAMA_COMPOSE_DIR="$HOME/ollama"
export OLLAMA_CONTAINER=ollama
export OLLAMA_HOST_URL=http://127.0.0.1:11434

./scripts/start-ollama.sh
uv run horizon setup   # uses the HTTP API — no local `ollama` CLI required
```

`horizon setup` will reuse an installed coder model such as `qwen2.5-coder:14b` when `qwen2.5-coder:latest` is missing.

Note: Docker Desktop on Mac does not expose Metal to the Linux container, so inference inside Docker is typically CPU-bound. For Metal acceleration, install the native macOS Ollama app instead.

### Windows (NVIDIA)

```powershell
uv sync --extra dev
.\scripts\start-ollama.ps1
uv run horizon setup
```

Set your OpenAI key for cloud fallback (never written to disk by Horizon):

```bash
export OPENAI_API_KEY="sk-..."
# optional:
export OPENAI_MODEL="gpt-4.1"
```

```powershell
$env:OPENAI_API_KEY = "sk-..."
$env:OPENAI_MODEL = "gpt-4.1"
```

## Usage

### Terminal

```bash
uv run horizon run "add retry with backoff" --project /path/to/app
```

Useful flags:

- `--mode auto|agent|ask` — `agent` edits code and requires tests; `ask` is docs/read-only (no edits, no tests); `auto` detects from the prompt (e.g. “how to run” → ask)
- `--test "pytest -q"` — override auto-detected test command
- `--max-local 3` — local edit-and-test rounds before escalation
- `--local-only` — never call OpenAI
- `--cloud` — skip local and use OpenAI only

Examples:

```bash
# Coding task (creates/edits files, must pass tests)
uv run horizon run "Create a Go API that returns Hello name" --project /path/to/empty --mode agent

# Documentation only (no file changes, no tests)
uv run horizon run "return the documentation about how to run it" --project /path/to/app --mode ask
```

### GUI control panel

```bash
uv run horizon serve
```

Opens a small local window (chat, tool log, diff) on `127.0.0.1`. Uses the native WebView (WebKit on macOS). If a window cannot be created, the URL is printed so you can open it in a browser.

## How it works

1. Detect the project's test command (`pytest`, `npm test`, `cargo test`, `go test ./...`, or `dotnet test`).
2. Run a tool loop on `horizon-coder` via Ollama (`list_dir`, `read_file`, `search`, `edit_file`, `write_file`, `run_tests`, `finish`).
3. After three failed test rounds (or repeated bad tool calls / timeouts), hand off the task, current diff, and last failure to OpenAI with the same tools.
4. `finish` is accepted only after the most recent `run_tests` exited 0.

There is no general shell. Paths stay inside the project root; writes to `.env`, key files, and `*.pem` are refused.
