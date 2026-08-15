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

Encoding decision (spec/06_poc_design.md §4): memory as an integer GiB version string. Multi-GPU uses
the largest single-device value. Returns ``None`` when no GPU memory is detectable, which makes the
plugin skip exporting ``__gpu_mem``. Model constraints are then vacuously satisfied.

Detection order:
  1. CONDA_OVERRIDE_GPU_MEM env var (CI / testing, mirrors CONDA_OVERRIDE_CUDA). "0" or "" -> None.
  2. NVIDIA via pynvml/nvidia-ml-py (nvmlDeviceGetMemoryInfo), same trust model as __cuda.
  3. Apple Silicon via Metal recommendedMaxWorkingSetSize, best-effort like the NVML path.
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
        value = int(float(raw))
    except (OverflowError, ValueError):
        return None
    return str(value) if value > 0 else None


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
    # work (already discounted from total unified RAM). Call the native frameworks directly so the
    # detector does not need PyObjC or a non-defaults dependency.
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    try:
        import ctypes
        from ctypes.util import find_library

        metal_path = find_library("Metal")
        objc_path = find_library("objc")
        if not metal_path or not objc_path:
            return None

        metal = ctypes.CDLL(metal_path)
        objc = ctypes.CDLL(objc_path)
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        device = metal.MTLCreateSystemDefaultDevice()
        if not device:
            return None

        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        selector = objc.sel_registerName(b"recommendedMaxWorkingSetSize")
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        objc.objc_msgSend.restype = ctypes.c_uint64
        best = int(objc.objc_msgSend(device, selector))
        if best <= 0:
            return None
        return str(best // (1024**3))  # bytes -> GiB, floored
    except Exception:
        return None


def detect_vram_gib() -> str | None:
    if "CONDA_OVERRIDE_GPU_MEM" in os.environ:
        return _from_override()
    nvml = _from_nvml()
    if nvml is not None:
        return nvml
    return _from_metal()
