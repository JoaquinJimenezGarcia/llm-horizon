"""Probe GPU free VRAM and render a GPU-tuned Ollama Modelfile."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_BASE_MODEL = "qwen2.5-coder:latest"
HORIZON_MODEL_NAME = "horizon-coder"
CONFIG_DIR = Path.home() / ".horizon"
HARDWARE_JSON = CONFIG_DIR / "hardware.json"

CTX_THRESHOLDS = (
    (6.5, 16384),
    (5.2, 8192),
    (0.0, 4096),
)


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

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> HardwareProfile:
        return cls(**data)


def _run_nvidia_smi() -> tuple[str, float, float]:
    """Return (gpu_name, total_mib, free_mib)."""
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("nvidia-smi not found; NVIDIA GPU required for local setup")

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


def choose_num_ctx(free_mib: float) -> tuple[int, str | None]:
    """Pick context size from free VRAM (MiB). Returns (num_ctx, warning)."""
    free_gb = free_mib / 1024.0
    for threshold_gb, ctx in CTX_THRESHOLDS:
        if free_gb >= threshold_gb:
            warning = None
            if ctx == 4096:
                warning = (
                    f"Only {free_gb:.1f} GB VRAM free. "
                    "Close other GPU apps for better local performance."
                )
            return ctx, warning
    return 4096, "Low free VRAM; using num_ctx 4096."


def probe_hardware(
    base_model: str = DEFAULT_BASE_MODEL,
    model_name: str = HORIZON_MODEL_NAME,
    *,
    free_mib: float | None = None,
    total_mib: float | None = None,
    gpu_name: str | None = None,
) -> HardwareProfile:
    """Build a hardware profile, optionally from injected VRAM numbers (for tests)."""
    if free_mib is None or total_mib is None or gpu_name is None:
        name, total, free = _run_nvidia_smi()
        gpu_name = gpu_name or name
        total_mib = total_mib if total_mib is not None else total
        free_mib = free_mib if free_mib is not None else free

    num_ctx, warning = choose_num_ctx(free_mib)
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
    )


def render_modelfile(profile: HardwareProfile) -> str:
    """Render an Ollama Modelfile for the tuned coding model."""
    return f"""FROM {profile.base_model}

PARAMETER num_ctx {profile.num_ctx}
PARAMETER num_gpu {profile.num_gpu}
PARAMETER temperature {profile.temperature}
PARAMETER top_p {profile.top_p}
PARAMETER repeat_penalty {profile.repeat_penalty}

SYSTEM \"\"\"You are Horizon, a careful coding agent. You read and edit project files, run the project's tests, and only finish when tests pass. Prefer small, exact edits. Never invent file contents you have not read.\"\"\"
"""


def save_profile(profile: HardwareProfile, path: Path = HARDWARE_JSON) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")
    return path


def load_profile(path: Path = HARDWARE_JSON) -> HardwareProfile | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return HardwareProfile.from_dict(data)


def create_ollama_model(profile: HardwareProfile, *, dry_run: bool = False) -> str:
    """Create or update the Ollama model. Returns the Modelfile text."""
    modelfile = render_modelfile(profile)
    if dry_run:
        return modelfile

    if shutil.which("ollama") is None:
        raise RuntimeError("ollama not found on PATH")

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    modelfile_path = CONFIG_DIR / "Modelfile"
    modelfile_path.write_text(modelfile, encoding="utf-8")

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

    save_profile(profile)
    return modelfile
