"""Hardware profile and Modelfile selection tests."""

from horizon.hardware import (
    ACCELERATOR_METAL,
    ACCELERATOR_NVIDIA,
    choose_num_ctx,
    create_payload,
    ollama_host,
    probe_hardware,
    render_modelfile,
    resolve_base_model,
)


def test_choose_num_ctx_high_vram():
    ctx, warning = choose_num_ctx(6.5 * 1024)
    assert ctx == 16384
    assert warning is None


def test_choose_num_ctx_mid_vram():
    ctx, warning = choose_num_ctx(5.2 * 1024)
    assert ctx == 8192
    assert warning is None


def test_choose_num_ctx_low_vram_warns():
    ctx, warning = choose_num_ctx(4.0 * 1024)
    assert ctx == 4096
    assert warning is not None
    assert "VRAM" in warning


def test_choose_num_ctx_unified_memory_label():
    ctx, warning = choose_num_ctx(4.0 * 1024, memory_label="unified memory")
    assert ctx == 4096
    assert warning is not None
    assert "unified memory" in warning


def test_probe_hardware_injected_free_vram():
    profile = probe_hardware(
        free_mib=7.0 * 1024,
        total_mib=8192,
        gpu_name="Fake RTX",
        accelerator=ACCELERATOR_NVIDIA,
    )
    assert profile.num_ctx == 16384
    assert profile.num_gpu == 99
    assert profile.temperature == 0.2
    assert profile.model_name == "horizon-coder"
    assert profile.accelerator == ACCELERATOR_NVIDIA
    assert profile.memory_label == "VRAM"


def test_probe_hardware_mid_bucket():
    profile = probe_hardware(
        free_mib=5.5 * 1024,
        total_mib=8192,
        gpu_name="Fake RTX",
        accelerator=ACCELERATOR_NVIDIA,
    )
    assert profile.num_ctx == 8192


def test_probe_hardware_apple_silicon_metal():
    profile = probe_hardware(
        free_mib=10.0 * 1024,
        total_mib=24 * 1024,
        gpu_name="Apple M3 Pro",
        accelerator=ACCELERATOR_METAL,
    )
    assert profile.accelerator == ACCELERATOR_METAL
    assert profile.memory_label == "unified memory"
    assert profile.num_ctx == 16384
    assert profile.num_gpu == 99
    assert profile.gpu_name == "Apple M3 Pro"


def test_probe_hardware_apple_silicon_low_memory_warns():
    profile = probe_hardware(
        free_mib=3.5 * 1024,
        total_mib=8 * 1024,
        gpu_name="Apple M1",
        accelerator=ACCELERATOR_METAL,
    )
    assert profile.num_ctx == 4096
    assert profile.warning is not None
    assert "unified memory" in profile.warning


def test_render_modelfile_contains_params():
    profile = probe_hardware(
        free_mib=5.5 * 1024,
        total_mib=8192,
        gpu_name="Fake",
        accelerator=ACCELERATOR_NVIDIA,
    )
    text = render_modelfile(profile)
    assert "FROM qwen2.5-coder:latest" in text
    assert "PARAMETER num_ctx 8192" in text
    assert "PARAMETER num_gpu 99" in text
    assert "PARAMETER temperature 0.2" in text


def test_render_modelfile_metal_still_offloads_layers():
    profile = probe_hardware(
        free_mib=8.0 * 1024,
        total_mib=16 * 1024,
        gpu_name="Apple M2",
        accelerator=ACCELERATOR_METAL,
    )
    text = render_modelfile(profile)
    assert "PARAMETER num_gpu 99" in text
    assert "PARAMETER num_ctx 16384" in text


def test_hardware_profile_roundtrip_includes_accelerator():
    profile = probe_hardware(
        free_mib=8.0 * 1024,
        total_mib=16 * 1024,
        gpu_name="Apple M2",
        accelerator=ACCELERATOR_METAL,
    )
    restored = type(profile).from_dict(profile.to_dict())
    assert restored.accelerator == ACCELERATOR_METAL
    assert restored.gpu_name == "Apple M2"
    assert restored.num_ctx == profile.num_ctx


def test_resolve_base_model_prefers_requested():
    assert (
        resolve_base_model(
            "qwen2.5-coder:latest",
            available=["qwen2.5-coder:latest", "qwen3:8b"],
        )
        == "qwen2.5-coder:latest"
    )


def test_resolve_base_model_falls_back_to_14b():
    assert (
        resolve_base_model(
            "qwen2.5-coder:latest",
            available=["qwen2.5-coder:14b", "qwen3:8b"],
        )
        == "qwen2.5-coder:14b"
    )


def test_resolve_base_model_uses_requested_installed_model():
    assert (
        resolve_base_model(
            "huihui_ai/qwen3-abliterated:14b",
            available=["huihui_ai/qwen3-abliterated:14b", "qwen3:8b"],
        )
        == "huihui_ai/qwen3-abliterated:14b"
    )


def test_create_payload_uses_http_api_fields():
    profile = probe_hardware(
        free_mib=8.0 * 1024,
        total_mib=16 * 1024,
        gpu_name="Apple M2",
        accelerator=ACCELERATOR_METAL,
        base_model="qwen2.5-coder:14b",
    )
    payload = create_payload(profile)
    assert payload["model"] == "horizon-coder"
    assert payload["from"] == "qwen2.5-coder:14b"
    assert payload["parameters"]["num_ctx"] == 16384
    assert payload["parameters"]["num_gpu"] == 99
    assert "system" in payload


def test_ollama_host_adds_scheme(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    monkeypatch.delenv("OLLAMA_HOST_URL", raising=False)
    assert ollama_host() == "http://127.0.0.1:11434"
