from conda_model_plugin import gpu_mem


def test_gpu_memory_override_is_floored(monkeypatch):
    monkeypatch.setenv("CONDA_OVERRIDE_GPU_MEM", "24.9")

    assert gpu_mem.detect_vram_gib() == "24"
