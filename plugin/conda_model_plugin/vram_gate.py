"""Enforce a package's ``__gpu_mem >=N`` VRAM floor at transaction time.

WHY THIS EXISTS. The floor is declared in a package's ``constrains`` (never ``depends``) so it stays
pixi/mamba-safe: a ``constrains`` entry against an ABSENT virtual package is vacuously satisfied, so a
model still solves where ``__gpu_mem`` isn't reported. The catch (VERIFIED 2026-08-09, libmamba 2.3.2):
libmamba treats ``constrains`` against a virtual package as a NO-OP -- it enforces ``constrains`` only
on packages actually pulled into the solve. So the floor is declared correctly but not yet ENFORCED by
the solver on its own. Until a solver honors constrains-on-virtual-packages, this hook enforces it.

THE RULE (exactly the spec agreed with the maintainer):
  * VRAM reported AND below the floor  -> FAIL (abort the transaction before anything links).
  * VRAM not reported                  -> PROCEED (the pixi/mamba/plugin-absent case; unknowable != low).

This is the SAME reported-and-low-only semantic ``constrains __gpu_mem >=N`` means -- we just run it
imperatively because the solver doesn't yet. It reads the floor from each package's own ``constrains``
metadata (fully generic, no per-model knowledge) and the detected VRAM from ``gpu_mem.detect_vram_gib``
(NVML / Metal, with ``CONDA_OVERRIDE_GPU_MEM`` checked first -- so CI on a memory-less builder can set
the override to the deployment host's VRAM and resolve the exact build the GPU box will run).

Under conda WITHOUT this plugin, or under pixi/mamba, the hook never runs -> VRAM is never "reported"
here -> PROCEED, which matches the rule. So enabling the gate does not break backward compatibility.

``CONDA_MODEL_NO_VRAM_GATE`` disables the check (escape hatch, mirrors ``CONDA_MODEL_NO_PREFETCH``).
"""

from __future__ import annotations

import os
import re

from . import gpu_mem

# Matches a `__gpu_mem >=N` (or `>N`) constrains entry; captures the integer GiB floor.
_FLOOR_RE = re.compile(r"__gpu_mem\s*>=?\s*(\d+)")


def _floor_of(prec) -> int | None:
    """The highest ``__gpu_mem`` floor (GiB) declared in a package's ``constrains``, or None."""
    best: int | None = None
    for entry in getattr(prec, "constrains", None) or ():
        m = _FLOOR_RE.search(str(entry))
        if m:
            n = int(m.group(1))
            best = n if best is None else max(best, n)
    return best


def check(link_precs) -> str | None:
    """Return a human-readable refusal message if a to-link package's floor exceeds detected VRAM.

    Returns None when the transaction is allowed to proceed: either nothing declares a floor, no VRAM
    is reported (unknowable -> proceed), or every declared floor is satisfied by the detected VRAM.
    """
    if os.environ.get("CONDA_MODEL_NO_VRAM_GATE"):
        return None

    floored = [(prec, f) for prec in (link_precs or ()) if (f := _floor_of(prec)) is not None]
    if not floored:
        return None  # nothing to gate

    detected = gpu_mem.detect_vram_gib()
    if detected is None:
        return None  # VRAM not reported -> PROCEED (pixi/mamba/no-GPU/plugin-absent)
    have = int(detected)

    violations = [(prec, f) for prec, f in floored if have < f]
    if not violations:
        return None  # every floor satisfied

    lines = [
        f"conda-model: refusing to install — detected GPU memory {have} GiB is below the "
        f"required floor for:",
    ]
    for prec, f in sorted(violations, key=lambda pf: pf[1], reverse=True):
        lines.append(f"  - {prec.name} needs __gpu_mem >={f} GiB (have {have} GiB)")
    lines.append(
        "Set CONDA_OVERRIDE_GPU_MEM=<GiB> to resolve as if more VRAM were present "
        "(e.g. CI building an artifact for a larger deployment host), "
        "or CONDA_MODEL_NO_VRAM_GATE=1 to bypass the check entirely."
    )
    return "\n".join(lines)
