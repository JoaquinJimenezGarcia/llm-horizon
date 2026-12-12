"""Hardware profile and Modelfile selection tests."""

from horizon.hardware import choose_num_ctx, probe_hardware, render_modelfile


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


def test_probe_hardware_injected_free_vram():
    profile = probe_hardware(
        free_mib=7.0 * 1024,
        total_mib=8192,
        gpu_name="Fake RTX",
    )
    assert profile.num_ctx == 16384
    assert profile.num_gpu == 99
    assert profile.temperature == 0.2
    assert profile.model_name == "horizon-coder"


def test_probe_hardware_mid_bucket():
    profile = probe_hardware(
        free_mib=5.5 * 1024,
        total_mib=8192,
        gpu_name="Fake RTX",
    )
    assert profile.num_ctx == 8192


def test_render_modelfile_contains_params():
    profile = probe_hardware(
        free_mib=5.5 * 1024,
        total_mib=8192,
        gpu_name="Fake",
    )
    text = render_modelfile(profile)
    assert "FROM qwen2.5-coder:latest" in text
    assert "PARAMETER num_ctx 8192" in text
    assert "PARAMETER num_gpu 99" in text
    assert "PARAMETER temperature 0.2" in text
