"""Probe local accelerator memory and render an Ollama-tuned Modelfile.

Supports:
- NVIDIA GPUs via nvidia-smi (Windows/Linux discrete cards)
- Apple Silicon via Metal + unified memory (macOS arm64)
"""

from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

DEFAULT_BASE_MODEL = "qwen2.5-coder:latest"
# Prefer these when DEFAULT_BASE_MODEL is not pulled (common with Docker installs).
PREFERRED_BASE_MODELS = (
    "qwen2.5-coder:latest",
    "qwen2.5-coder:14b",
    "qwen2.5-coder:7b",
    "qwen2.5-coder",
)
HORIZON_MODEL_NAME = "horizon-coder"
CONFIG_DIR = Path.home() / ".horizon"
HARDWARE_JSON = CONFIG_DIR / "hardware.json"
SETTINGS_JSON = CONFIG_DIR / "settings.json"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"

# Free-memory → context window. Same buckets for discrete VRAM and unified RAM;
# Apple Silicon leaves less headroom for the OS, so free-memory based selection
# stays conservative automatically.
CTX_THRESHOLDS = (
    (6.5, 16384),
    (5.2, 8192),
    (0.0, 4096),
)

ACCELERATOR_NVIDIA = "nvidia"
ACCELERATOR_METAL = "metal"


@dataclass
class HardwareProfile:
    gpu_name: str
    vram_total_mib: float
    vram_free_mib: float
    num_ctx: int
    num_gpu: int
    base_model: str
    model_name: str
    temperature: float
    top_p: float
    repeat_penalty: float
    warning: str | None = None
    accelerator: str = ACCELERATOR_NVIDIA

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> HardwareProfile:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    @property
    def memory_label(self) -> str:
        return "unified memory" if self.accelerator == ACCELERATOR_METAL else "VRAM"


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def _run_nvidia_smi() -> tuple[str, float, float]:
    """Return (gpu_name, total_mib, free_mib)."""
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("nvidia-smi not found; NVIDIA GPU required for NVIDIA setup")

    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {result.stderr.strip()}")

    line = result.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        raise RuntimeError(f"unexpected nvidia-smi output: {line!r}")

    name = parts[0]
    total = float(parts[1])
    free = float(parts[2])
    return name, total, free


def _macos_page_size_and_counts() -> tuple[int, dict[str, int]]:
    """Parse `vm_stat` into (page_size_bytes, {label: page_count})."""
    result = subprocess.run(
        ["vm_stat"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"vm_stat failed: {result.stderr.strip()}")

    text = result.stdout
    page_size = 4096
    match = re.search(r"page size of (\d+) bytes", text, re.IGNORECASE)
    if match:
        page_size = int(match.group(1))

    counts: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, rest = line.partition(":")
        key = key.strip().lower()
        num = re.search(r"(\d+)", rest.replace(".", ""))
        if num:
            counts[key] = int(num.group(1))
    return page_size, counts


def _apple_chip_name() -> str:
    """Best-effort Apple chip label (e.g. 'Apple M3 Pro')."""
    for cmd in (
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        ["sysctl", "-n", "hw.model"],
    ):
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode == 0:
            name = (result.stdout or "").strip()
            if name:
                return name
    return "Apple Silicon"


def _run_macos_memory() -> tuple[str, float, float]:
    """Return (chip_name, total_mib, free_mib) from unified memory."""
    total_result = subprocess.run(
        ["sysctl", "-n", "hw.memsize"],
        capture_output=True,
        text=True,
        check=False,
    )
    if total_result.returncode != 0:
        raise RuntimeError(f"sysctl hw.memsize failed: {total_result.stderr.strip()}")

    total_bytes = int(total_result.stdout.strip())
    total_mib = total_bytes / (1024.0 * 1024.0)

    page_size, counts = _macos_page_size_and_counts()
    # Approximate reclaimable memory available to a new Ollama process.
    reclaimable_pages = (
        counts.get("pages free", 0)
        + counts.get("pages inactive", 0)
        + counts.get("pages speculative", 0)
        + counts.get("pages purgeable", 0)
    )
    free_mib = (reclaimable_pages * page_size) / (1024.0 * 1024.0)
    # Never report more free than total; clamp noisy vm_stat estimates.
    free_mib = max(0.0, min(free_mib, total_mib))

    return _apple_chip_name(), total_mib, free_mib


def detect_accelerator() -> str:
    """Pick the local accelerator backend."""
    if is_apple_silicon():
        return ACCELERATOR_METAL
    if shutil.which("nvidia-smi") is not None:
        return ACCELERATOR_NVIDIA
    if sys.platform == "darwin":
        raise RuntimeError(
            "Horizon local setup on macOS requires Apple Silicon (M-series) for Metal. "
            "Intel Macs without an NVIDIA GPU are not supported for local models."
        )
    raise RuntimeError(
        "No supported accelerator found. Install an NVIDIA GPU + drivers "
        "(nvidia-smi) or run on Apple Silicon macOS."
    )


def probe_memory() -> tuple[str, str, float, float]:
    """Return (accelerator, name, total_mib, free_mib)."""
    accelerator = detect_accelerator()
    if accelerator == ACCELERATOR_METAL:
        name, total, free = _run_macos_memory()
        return accelerator, name, total, free
    name, total, free = _run_nvidia_smi()
    return accelerator, name, total, free


def choose_num_ctx(
    free_mib: float,
    *,
    memory_label: str = "VRAM",
) -> tuple[int, str | None]:
    """Pick context size from free memory (MiB). Returns (num_ctx, warning)."""
    free_gb = free_mib / 1024.0
    for threshold_gb, ctx in CTX_THRESHOLDS:
        if free_gb >= threshold_gb:
            warning = None
            if ctx == 4096:
                warning = (
                    f"Only {free_gb:.1f} GB {memory_label} free. "
                    "Close other apps for better local performance."
                )
            return ctx, warning
    return 4096, f"Low free {memory_label}; using num_ctx 4096."


def probe_hardware(
    base_model: str = DEFAULT_BASE_MODEL,
    model_name: str = HORIZON_MODEL_NAME,
    *,
    free_mib: float | None = None,
    total_mib: float | None = None,
    gpu_name: str | None = None,
    accelerator: str | None = None,
) -> HardwareProfile:
    """Build a hardware profile, optionally from injected memory numbers (for tests)."""
    if free_mib is None or total_mib is None or gpu_name is None:
        detected_accel, name, total, free = probe_memory()
        accelerator = accelerator or detected_accel
        gpu_name = gpu_name or name
        total_mib = total_mib if total_mib is not None else total
        free_mib = free_mib if free_mib is not None else free
    elif accelerator is None:
        accelerator = ACCELERATOR_METAL if is_apple_silicon() else ACCELERATOR_NVIDIA

    memory_label = (
        "unified memory" if accelerator == ACCELERATOR_METAL else "VRAM"
    )
    num_ctx, warning = choose_num_ctx(free_mib, memory_label=memory_label)

    # Offload every layer: CUDA on NVIDIA, Metal on Apple Silicon.
    return HardwareProfile(
        gpu_name=gpu_name,
        vram_total_mib=total_mib,
        vram_free_mib=free_mib,
        num_ctx=num_ctx,
        num_gpu=99,
        base_model=base_model,
        model_name=model_name,
        temperature=0.2,
        top_p=0.9,
        repeat_penalty=1.05,
        warning=warning,
        accelerator=accelerator,
    )


HORIZON_SYSTEM_PROMPT = (
    "You are Horizon, a careful coding agent. You read and edit project files, "
    "run the project's tests, and only finish when tests pass. Prefer small, "
    "exact edits. Never invent file contents you have not read."
)


def ollama_host() -> str:
    import os

    raw = (
        os.environ.get("OLLAMA_HOST_URL")
        or os.environ.get("OLLAMA_HOST")
        or DEFAULT_OLLAMA_HOST
    ).strip().rstrip("/")
    # Official Ollama often sets OLLAMA_HOST=127.0.0.1:11434 (no scheme).
    if raw and "://" not in raw:
        raw = f"http://{raw}"
    # Binding address 0.0.0.0 is not a useful client URL.
    if raw.endswith("://0.0.0.0:11434") or raw.endswith("://0.0.0.0"):
        return DEFAULT_OLLAMA_HOST
    return raw or DEFAULT_OLLAMA_HOST


def ollama_openai_base_url(host: str | None = None) -> str:
    """OpenAI-compatible /v1 URL for the local Ollama server."""
    base = (host or ollama_host()).rstrip("/")
    if base.endswith("/v1"):
        return base
    return f"{base}/v1"


def pull_model_hint(model: str = DEFAULT_BASE_MODEL) -> str:
    """Command hint for installing a missing Ollama model."""
    if shutil.which("ollama"):
        return f"ollama pull {model}"
    return f"docker exec ollama ollama pull {model}"


def load_settings(path: Path | None = None) -> dict:
    path = path or SETTINGS_JSON
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(data: dict, path: Path | None = None) -> Path:
    path = path or SETTINGS_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def saved_local_model(path: Path | None = None) -> str | None:
    name = str(load_settings(path).get("local_model") or "").strip()
    return name or None


def save_local_model(name: str, path: Path | None = None) -> str:
    model = (name or "").strip()
    if not model:
        raise ValueError("local model name is empty")
    data = load_settings(path)
    data["local_model"] = model
    save_settings(data, path)
    return model


def sort_ollama_models(names: list[str]) -> list[str]:
    """Put horizon-coder first, then coder models, then the rest."""

    def key(name: str) -> tuple[int, str]:
        lowered = name.lower()
        if name == HORIZON_MODEL_NAME or name.startswith(f"{HORIZON_MODEL_NAME}:"):
            return (0, lowered)
        if "coder" in lowered:
            return (1, lowered)
        return (2, lowered)

    unique: list[str] = []
    seen: set[str] = set()
    for name in names:
        cleaned = (name or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique.append(cleaned)
    return sorted(unique, key=key)


def match_installed_model(requested: str, available: list[str]) -> str | None:
    """Return the installed tag for a requested model name, if present."""
    wanted = (requested or "").strip()
    if not wanted:
        return None
    name_set = set(available)
    if wanted in name_set:
        return wanted
    for name in available:
        if name == wanted or name.startswith(f"{wanted}:"):
            return name
        if wanted.startswith(f"{name}:"):
            return name
    return None


def resolve_local_model(
    requested: str | None = None,
    *,
    available: list[str] | None = None,
    host: str | None = None,
    settings_path: Path | None = None,
) -> str:
    """Pick the Ollama model Horizon should call.

    Preference order:
    1. Explicit request (CLI flag / UI selection)
    2. Saved choice in ~/.horizon/settings.json, if still installed
    3. horizon-coder, if installed
    4. A coder model, then any installed model
    5. horizon-coder as a last-resort name
    """
    names = available
    if names is None:
        try:
            names = list_ollama_models(host)
        except RuntimeError:
            names = []
    names = sort_ollama_models(names)

    explicit = (requested or "").strip()
    if explicit:
        return match_installed_model(explicit, names) or explicit

    saved = saved_local_model(settings_path)
    if saved:
        matched = match_installed_model(saved, names)
        if matched:
            return matched
        if not names:
            return saved

    horizon = match_installed_model(HORIZON_MODEL_NAME, names)
    if horizon:
        return horizon

    for name in names:
        if "coder" in name.lower():
            return name
    if names:
        return names[0]
    return HORIZON_MODEL_NAME


def ollama_models_status(host: str | None = None) -> dict:
    """Snapshot of reachable Ollama models plus the current Horizon selection."""
    base = host or ollama_host()
    try:
        models = sort_ollama_models(list_ollama_models(base))
    except RuntimeError as exc:
        selected = saved_local_model() or HORIZON_MODEL_NAME
        return {
            "ok": False,
            "host": base,
            "models": [],
            "selected": selected,
            "error": str(exc),
        }
    selected = resolve_local_model(available=models, host=base)
    return {
        "ok": True,
        "host": base,
        "models": models,
        "selected": selected,
        "error": None,
    }


def render_modelfile(profile: HardwareProfile) -> str:
    """Render an Ollama Modelfile for the tuned coding model."""
    return f"""FROM {profile.base_model}

PARAMETER num_ctx {profile.num_ctx}
PARAMETER num_gpu {profile.num_gpu}
PARAMETER temperature {profile.temperature}
PARAMETER top_p {profile.top_p}
PARAMETER repeat_penalty {profile.repeat_penalty}

SYSTEM \"\"\"{HORIZON_SYSTEM_PROMPT}\"\"\"
"""


def create_payload(profile: HardwareProfile) -> dict:
    """JSON body for POST /api/create (works with Docker and native Ollama)."""
    return {
        "model": profile.model_name,
        "from": profile.base_model,
        "system": HORIZON_SYSTEM_PROMPT,
        "parameters": {
            "num_ctx": profile.num_ctx,
            "num_gpu": profile.num_gpu,
            "temperature": profile.temperature,
            "top_p": profile.top_p,
            "repeat_penalty": profile.repeat_penalty,
        },
        "stream": False,
    }


def save_profile(profile: HardwareProfile, path: Path = HARDWARE_JSON) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")
    return path


def load_profile(path: Path = HARDWARE_JSON) -> HardwareProfile | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return HardwareProfile.from_dict(data)


def list_ollama_models(host: str | None = None) -> list[str]:
    """Return installed model names from the Ollama HTTP API."""
    import httpx

    base = host or ollama_host()
    try:
        response = httpx.get(f"{base}/api/tags", timeout=5.0)
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Ollama is not reachable at {base}. "
            "Run ./scripts/start-ollama.sh (Docker or native) and retry."
        ) from exc
    data = response.json()
    return [m.get("name", "") for m in data.get("models", []) if m.get("name")]


def resolve_base_model(
    requested: str = DEFAULT_BASE_MODEL,
    *,
    available: list[str] | None = None,
    host: str | None = None,
) -> str:
    """Pick an installed base model, falling back across preferred coder tags."""
    names = available if available is not None else list_ollama_models(host)
    matched = match_installed_model(requested, names)
    if matched:
        return matched
    name_set = set(names)
    for candidate in PREFERRED_BASE_MODELS:
        matched = match_installed_model(candidate, names)
        if matched:
            return matched
        if candidate in name_set:
            return candidate
        for name in names:
            if name.startswith("qwen2.5-coder"):
                return name
    for name in sort_ollama_models(names):
        if "coder" in name.lower():
            return name
    if names:
        return sort_ollama_models(names)[0]
    raise RuntimeError(
        f"No Ollama models installed. Pull a base model first, e.g. "
        f"{pull_model_hint(requested)}"
    )


def _raise_if_create_event_failed(event: dict) -> None:
    if err := event.get("error"):
        raise RuntimeError(f"ollama create failed: {err}")
    status = str(event.get("status") or "")
    if status and "error" in status.lower():
        raise RuntimeError(f"ollama create failed: {status}")


def _create_via_http(profile: HardwareProfile, host: str) -> None:
    import httpx

    payload = create_payload(profile)
    try:
        with httpx.Client(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
            response = client.post(f"{host}/api/create", json=payload)
            body = response.text
            if response.status_code >= 400:
                raise RuntimeError(
                    f"ollama create HTTP {response.status_code}: {body[:500]}"
                )
            # stream:false → one JSON object; stream:true → NDJSON lines.
            chunks = [line for line in body.splitlines() if line.strip()]
            if not chunks:
                return
            for line in chunks:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    _raise_if_create_event_failed(event)
    except RuntimeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"ollama create via HTTP failed: {exc}") from exc


def _create_via_cli(profile: HardwareProfile, modelfile_path: Path) -> None:
    result = subprocess.run(
        ["ollama", "create", profile.model_name, "-f", str(modelfile_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ollama create failed: {result.stderr.strip() or result.stdout.strip()}"
        )


def create_ollama_model(profile: HardwareProfile, *, dry_run: bool = False) -> str:
    """Create or update the Ollama model via HTTP (Docker-friendly) or CLI."""
    modelfile = render_modelfile(profile)
    if dry_run:
        return modelfile

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    modelfile_path = CONFIG_DIR / "Modelfile"
    modelfile_path.write_text(modelfile, encoding="utf-8")

    host = ollama_host()
    # Prefer HTTP so Docker installs work without a local `ollama` binary.
    try:
        list_ollama_models(host)
        _create_via_http(profile, host)
    except RuntimeError as http_exc:
        if shutil.which("ollama") is None:
            raise http_exc
        try:
            _create_via_cli(profile, modelfile_path)
        except RuntimeError as cli_exc:
            raise RuntimeError(
                f"{http_exc}; CLI fallback also failed: {cli_exc}"
            ) from cli_exc

    save_profile(profile)
    save_local_model(profile.model_name)
    return modelfile
