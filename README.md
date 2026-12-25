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

`horizon setup` will reuse an installed model when `qwen2.5-coder:latest` is missing: first another `qwen2.5-coder` tag, then any coder model, then any model already pulled on that Ollama instance. Pass `--base-model` to choose a specific installed model.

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

## Choose a local model

Horizon talks to the Ollama HTTP API at `http://127.0.0.1:11434` (native app or Docker). It lists whatever models that instance has pulled and uses the one you pick.

```bash
# List models on the running Ollama instance
uv run horizon models

# Save a default for later run / ask / GUI / Quick Ask
uv run horizon models --use huihui_ai/qwen3-abliterated:14b

# Or pick a model for a single command
uv run horizon ask "What is a context window?" --local-model huihui_ai/qwen3-abliterated:latest
uv run horizon run "add retry with backoff" --project /path/to/app --local-model horizon-coder
```

The GUI control panel and the macOS Quick Ask panel both show a **Local Ollama model** menu filled from `/api/tags`. The last choice is stored in `~/.horizon/settings.json`. If nothing is saved, Horizon prefers `horizon-coder`, then a coder model, then the first installed model.

## Usage

### Terminal

```bash
uv run horizon run "add retry with backoff" --project /path/to/app
```

Useful flags:

- `--mode auto|agent|ask` — `agent` edits code and requires tests; `ask` is docs/read-only (no edits, no tests); `auto` detects from the prompt (e.g. “how to run” → ask)
- `--local-model NAME` — Ollama model for the local phase (defaults to the saved choice, then an installed model)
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

### Quick ask (no project)

Reply-only Q&A against the local `horizon-coder` model. No project root, no file edits, no tools:

```bash
uv run horizon ask "What is a context window?"
uv run horizon ask "Explain binary search" --local-only
uv run horizon ask "Summarize this error" --local-model qwen2.5-coder:latest
```

If the local model is unreachable and `OPENAI_API_KEY` is set, quick ask falls back to OpenAI (same idea as the coding agent). Use `--local-only` to disable that.

### GUI control panel

```bash
uv run horizon serve
```

Opens a small local window (chat, tool log, diff) on `127.0.0.1`. Uses the native WebView (WebKit on macOS). If a window cannot be created, the URL is printed so you can open it in a browser.

### macOS app (Dock + menu bar)

On Apple Silicon / Intel Macs you can run Horizon as a normal `.app` with a Dock icon and a menu-bar Quick Ask panel — no day-to-day `uv run` after install.

**Dev launch (from this repo):**

```bash
uv sync --extra dev
uv run horizon app
```

- Dock / main window: the existing Horizon GUI control panel (WKWebView → local server).
- Menu bar label: **Ask** (plus a sun-horizon glyph) in the Mac menu bar (top right, near Wi‑Fi / Control Center). Click it to open a compact Quick Ask panel (same reply-only path as `horizon ask`). Show Horizon / Quit are available from that panel.

**macOS 26 (Tahoe) important:** menu-bar extras are hosted by Control Center and gated by **System Settings → Menu Bar → Allow in the Menu Bar**. Always launch the real **`Horizon.app`** (Finder / `open`), not bare `uv run horizon app` — the `.app` uses a Mach-O launcher so Control Center sees bundle id `ai.local.horizon.desktop`. If the Dock window opens but **Ask** is missing: enable Horizon in that allow-list, or use **Reset Control Center…**, then reopen. Logs: `~/Library/Logs/Horizon/macos.log`.

**Build `Horizon.app`:**

```bash
chmod +x ./scripts/build-macos-app.sh
./scripts/build-macos-app.sh
```

This generates icons, bundles CPython + deps into `dist/Horizon.app`, and compiles `Contents/MacOS/Horizon` (keeps `.app` identity for the menu bar).

**Install / see “Ask” next to Wi‑Fi:**

```bash
# Quit every old Horizon instance first (⌘Q).
./scripts/build-macos-app.sh
rm -rf /Applications/Horizon.app
cp -R dist/Horizon.app /Applications/
xattr -dr com.apple.quarantine /Applications/Horizon.app
open /Applications/Horizon.app
```

You should see a sun-horizon glyph + **Ask** near Wi‑Fi / Control Center. Click it for Quick Ask.

First launch may be blocked by Gatekeeper (the build is **ad-hoc unsigned**, not notarized). Clear quarantine or open once via Finder:

```bash
xattr -dr com.apple.quarantine /Applications/Horizon.app
# or: right-click Horizon.app → Open
```

Signing and Apple notarization are out of scope for this script — add your own Developer ID if you distribute beyond your machine.

Icons are produced by `scripts/generate-macos-icon.py` (slate disc + sand horizon + amber arc; bold template menu-bar glyph). At runtime the menu-bar item prefers the system `sun.horizon` SF Symbol, then falls back to `StatusItem.png` / a drawn template. Rebuilds refresh `packaging/macos/icons/` and `src/horizon/macos/resources/StatusItem.png`.

## How it works

1. Detect the project's test command (`pytest`, `npm test`, `cargo test`, `go test ./...`, or `dotnet test`).
2. Run a tool loop on `horizon-coder` via Ollama (`list_dir`, `read_file`, `search`, `edit_file`, `write_file`, `run_tests`, `finish`).
3. After three failed test rounds (or repeated bad tool calls / timeouts), hand off the task, current diff, and last failure to OpenAI with the same tools.
4. `finish` is accepted only after the most recent `run_tests` exited 0.

There is no general shell. Paths stay inside the project root; writes to `.env`, key files, and `*.pem` are refused.
