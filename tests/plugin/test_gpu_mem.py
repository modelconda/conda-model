import sys
import types
from types import SimpleNamespace

import conda_model_plugin
import pytest
from conda_model_plugin import gpu_mem, vram_gate

GIB = 1024**3


def _fake_nvml(monkeypatch, totals_gib):
    """Install a fake pynvml that reports one device per total, in GiB."""
    module = types.ModuleType("pynvml")
    module.nvmlInit = lambda: None
    module.nvmlShutdown = lambda: None
    module.nvmlDeviceGetCount = lambda: len(totals_gib)
    module.nvmlDeviceGetHandleByIndex = lambda index: index
    module.nvmlDeviceGetMemoryInfo = lambda handle: SimpleNamespace(
        total=int(totals_gib[handle] * GIB)
    )
    monkeypatch.setitem(sys.modules, "pynvml", module)


def _no_nvml(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)


def _fail(name):
    def detector():
        raise AssertionError(f"{name} must not be consulted")

    return detector


@pytest.fixture(autouse=True)
def _no_override(monkeypatch):
    monkeypatch.delenv("CONDA_OVERRIDE_GPU_MEM", raising=False)
    monkeypatch.delenv("CONDA_MODEL_NO_VRAM_GATE", raising=False)


def test_gpu_memory_override_is_floored(monkeypatch):
    monkeypatch.setenv("CONDA_OVERRIDE_GPU_MEM", "24.9")

    assert gpu_mem.detect_vram_gib() == "24"


@pytest.mark.parametrize(
    ("totals", "expected"),
    [
        ([8, 24], "24"),
        ([24, 8], "24"),
        ([8, 8], "8"),
        ([15.75], "15"),
        ([16], "16"),
    ],
)
def test_nvml_reports_the_largest_device_total_in_whole_gib(
    monkeypatch, totals, expected
):
    _fake_nvml(monkeypatch, totals)
    monkeypatch.setattr(gpu_mem, "_from_metal", _fail("Metal"))

    assert gpu_mem.detect_vram_gib() == expected


@pytest.mark.parametrize(("total", "refused"), [(15.75, True), (16, False)])
def test_detected_memory_is_checked_against_the_floor(monkeypatch, total, refused):
    _fake_nvml(monkeypatch, [total])
    model = SimpleNamespace(name="model", constrains=["__gpu_mem >=16"], depends=[])

    assert (vram_gate.check([model]) is not None) == refused


@pytest.mark.parametrize("nvml", ["missing", "zero"])
def test_metal_is_tried_when_nvml_reports_nothing(monkeypatch, nvml):
    if nvml == "missing":
        _no_nvml(monkeypatch)
    else:
        _fake_nvml(monkeypatch, [0])
    monkeypatch.setattr(gpu_mem, "_from_metal", lambda: "12")

    assert gpu_mem.detect_vram_gib() == "12"


def test_gpu_mem_is_omitted_and_install_allowed_without_a_detector(monkeypatch):
    _no_nvml(monkeypatch)
    monkeypatch.setattr(gpu_mem, "_from_metal", lambda: None)
    model = SimpleNamespace(name="model", constrains=["__gpu_mem >=16"], depends=[])

    assert gpu_mem.detect_vram_gib() is None
    assert list(conda_model_plugin.conda_virtual_packages()) == []
    assert vram_gate.check([model]) is None


@pytest.mark.parametrize(("override", "expected"), [("24", "24"), ("8", "8")])
def test_override_is_used_instead_of_detection(monkeypatch, override, expected):
    monkeypatch.setattr(gpu_mem, "_from_nvml", _fail("NVML"))
    monkeypatch.setattr(gpu_mem, "_from_metal", _fail("Metal"))
    monkeypatch.setenv("CONDA_OVERRIDE_GPU_MEM", override)

    assert gpu_mem.detect_vram_gib() == expected


@pytest.mark.parametrize("override", ["", "0"])
def test_empty_or_zero_override_suppresses_detection(monkeypatch, override):
    monkeypatch.setattr(gpu_mem, "_from_nvml", _fail("NVML"))
    monkeypatch.setattr(gpu_mem, "_from_metal", _fail("Metal"))
    monkeypatch.setenv("CONDA_OVERRIDE_GPU_MEM", override)

    assert gpu_mem.detect_vram_gib() is None
    assert list(conda_model_plugin.conda_virtual_packages()) == []


def test_unsetting_the_override_restores_detection(monkeypatch):
    _fake_nvml(monkeypatch, [24])
    monkeypatch.setenv("CONDA_OVERRIDE_GPU_MEM", "8")
    assert gpu_mem.detect_vram_gib() == "8"

    monkeypatch.delenv("CONDA_OVERRIDE_GPU_MEM")

    assert gpu_mem.detect_vram_gib() == "24"
