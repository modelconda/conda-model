"""Detect GPU-addressable working-set memory (GiB) for the ``__gpu_mem`` virtual package.

``__gpu_mem`` means "GPU-addressable working-set ceiling," reported honestly per platform (one
virtual package, not a discrete-vs-unified split -- see spec/BACKLOG.md, decided 2026-08-03):
  * Discrete NVIDIA: ``nvmlDeviceGetMemoryInfo().total`` (nominal VRAM).
  * Apple Silicon:   Metal ``recommendedMaxWorkingSetSize`` -- the OS's own conservative budget for
                     GPU work, already discounted for shared memory (~2/3-3/4 of RAM). NOT raw RAM,
                     which would be a false-permit (memory shared with OS/apps).
Both are the same kind of number: a nominal GPU-usable ceiling. Platform capability (can this engine
run here at all?) is gated separately by ``__cuda``/arch on the engine, so a truthful Mac memory
number cannot permit anything whose engine can't run there.

Encoding decision (spec/06_poc_design.md §4): memory as an integer GiB version string; multi-GPU ->
max single-device. Returns ``None`` when no GPU memory is detectable, which makes the plugin skip
exporting ``__gpu_mem`` entirely -> any ``>=N`` constraint is unsatisfiable -> solve-time refusal.

Detection order:
  1. CONDA_OVERRIDE_GPU_MEM env var (CI / testing, mirrors CONDA_OVERRIDE_CUDA). "0" or "" -> None.
  2. NVIDIA via pynvml/nvidia-ml-py (nvmlDeviceGetMemoryInfo), same trust model as __cuda.
  3. Apple Silicon via Metal recommendedMaxWorkingSetSize (PyObjC), best-effort like the NVML path.
"""

from __future__ import annotations

import os
import platform


def _from_override() -> str | None:
    raw = os.environ.get("CONDA_OVERRIDE_GPU_MEM")
    if raw is None:
        return None
    raw = raw.strip()
    if raw in ("", "0"):
        return None
    # Accept "24" or "24.5" -> floor to whole GiB (version ordering is on integers, R3 §2 caveat).
    try:
        return str(int(float(raw)))
    except ValueError:
        return None


def _from_nvml() -> str | None:
    try:
        import pynvml  # nvidia-ml-py
    except Exception:
        return None
    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        best = 0
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            best = max(best, mem.total)
        pynvml.nvmlShutdown()
        if best <= 0:
            return None
        return str(best // (1024**3))  # bytes -> GiB, floored
    except Exception:
        return None


def _from_metal() -> str | None:
    # Apple Silicon only: Metal's recommendedMaxWorkingSetSize is the OS-reported budget for GPU
    # work (already discounted from total unified RAM). Reached via PyObjC, which may be absent ->
    # best-effort, same as the NVML path.
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    try:
        import Metal  # pyobjc-framework-Metal
    except Exception:
        return None
    try:
        dev = Metal.MTLCreateSystemDefaultDevice()
        if dev is None:
            return None
        best = int(dev.recommendedMaxWorkingSetSize())
        if best <= 0:
            return None
        return str(best // (1024**3))  # bytes -> GiB, floored
    except Exception:
        return None


def detect_vram_gib() -> str | None:
    override = _from_override()
    if override is not None:
        return override
    nvml = _from_nvml()
    if nvml is not None:
        return nvml
    return _from_metal()
