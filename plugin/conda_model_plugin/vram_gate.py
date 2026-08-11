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

Only NEWLY ADDED packages are gated: a to-link package whose name is also in the unlink set is an
already-installed package being re-linked (python bump, `conda update`, any env surgery), and refusing
it would wedge every future transaction in an env that legitimately contains an over-floor model
(installed via override, or before the host shrank). The floor guards what a transaction introduces,
not what the env already holds.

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

# Matches a `__gpu_mem >=N` (raw-string) or `__gpu_mem[version='>=N']` (MatchSpec bracket-form)
# constrains entry; captures the operator (`>=` or strict `>`) and the integer GiB floor. `\D*?`
# lazily bridges whatever separates the name from the operator (space, `[version='`, ...).
_FLOOR_RE = re.compile(r"__gpu_mem\D*?(>=?)\s*(\d+)")


def _floor_of(prec) -> tuple[str, int] | None:
    """The strictest ``__gpu_mem`` floor declared in a package's ``constrains``, as (op, GiB).

    Between entries with the same GiB value, strict ``>`` beats ``>=`` (it excludes the boundary).
    Returns None when no floor is declared.
    """
    best: tuple[str, int] | None = None
    for entry in getattr(prec, "constrains", None) or ():
        m = _FLOOR_RE.search(str(entry))
        if m:
            op, n = m.group(1), int(m.group(2))
            if best is None or n > best[1] or (n == best[1] and op == ">"):
                best = (op, n)
    return best


def _gate_disabled() -> bool:
    # Mirror gpu_mem._from_override: '' and '0' mean UNSET, so `CONDA_MODEL_NO_VRAM_GATE=0`
    # keeps the gate ON (an enforcement flag must not be disabled by the natural 'off' spelling).
    return os.environ.get("CONDA_MODEL_NO_VRAM_GATE", "").strip() not in ("", "0")


def check(link_precs, unlink_precs=()) -> str | None:
    """Return a human-readable refusal message if a to-link package's floor exceeds detected VRAM.

    Returns None when the transaction is allowed to proceed: either nothing declares a floor, no VRAM
    is reported (unknowable -> proceed), or every declared floor is satisfied by the detected VRAM.

    Only packages NEW to the env are gated: a to-link name that also appears in ``unlink_precs`` is an
    already-installed package being re-linked (update/downgrade/env surgery), and refusing it would
    permanently wedge unrelated transactions in an env that already contains an over-floor model.
    """
    if _gate_disabled():
        return None

    relinked = {prec.name for prec in (unlink_precs or ())}
    floored = [
        (prec, f)
        for prec in (link_precs or ())
        if prec.name not in relinked and (f := _floor_of(prec)) is not None
    ]
    if not floored:
        return None  # nothing to gate

    detected = gpu_mem.detect_vram_gib()
    if detected is None:
        return None  # VRAM not reported -> PROCEED (pixi/mamba/no-GPU/plugin-absent)
    have = int(detected)

    violations = [
        (prec, op, n)
        for prec, (op, n) in floored
        if (have < n) or (op == ">" and have == n)
    ]
    if not violations:
        return None  # every floor satisfied

    lines = [
        f"conda-model: refusing to install — detected GPU memory {have} GiB is below the "
        f"required floor for:",
    ]
    for prec, op, n in sorted(violations, key=lambda v: v[2], reverse=True):
        lines.append(f"  - {prec.name} needs __gpu_mem {op}{n} GiB (have {have} GiB)")
    lines.append(
        "Set CONDA_OVERRIDE_GPU_MEM=<GiB> to resolve as if more VRAM were present "
        "(e.g. CI building an artifact for a larger deployment host), "
        "or CONDA_MODEL_NO_VRAM_GATE=1 to bypass the check entirely."
    )
    return "\n".join(lines)
