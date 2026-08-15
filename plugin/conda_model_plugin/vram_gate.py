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
import sys
from collections import deque

from conda.exceptions import CondaError

from . import gpu_mem


class CondaModelMemoryError(CondaError):
    """A to-link model's ``__gpu_mem`` floor exceeds the host's detected GPU memory.

    A conda ``CondaError`` subclass so it aborts the command like any other solve-time refusal, and so
    conda's CLI prints ``CondaModelMemoryError: <message>`` -- the class name IS the visible prefix
    (conda renders exceptions via ``repr``), carrying the conda-model signal without a redundant text
    tag. The tree-formatted message is built by ``check()``; ``reportable`` stays False (inherited): this
    is expected user-facing feedback, not a conda bug to file.
    """


# Matches a `__gpu_mem >=N` (raw-string) or `__gpu_mem[version='>=N']` (MatchSpec bracket-form)
# constrains entry; captures the operator (`>=` or strict `>`) and the integer GiB floor. `\D*?`
# lazily bridges whatever separates the name from the operator (space, `[version='`, ...).
_FLOOR_RE = re.compile(r"__gpu_mem\D*?(>=?)\s*(\d+)")

# Leading run of a depends/constrains spec up to the first space or version/build/bracket operator --
# i.e. the bare package name from "name", "name >=1", "name[version='>=1']", "name 1.* h_0", etc.
_DEP_NAME_RE = re.compile(r"[\s\[<>=!~|]")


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


def _dep_name(spec: str) -> str:
    """The bare package name from a depends/constrains spec string ("qwen >=1" -> "qwen")."""
    return _DEP_NAME_RE.split(str(spec).strip(), 1)[0]


def _requester_chain(prec, link_precs) -> list[str]:
    """Names from a top-level requested package down to ``prec``, e.g. ``[doc-summarizer, qwen…]``.

    The VRAM floor usually rides a MODEL that the user pulled in *transitively* (``conda install
    doc-summarizer`` -> the tool depends on ``qwen2.5-0.5b-gguf``, and the floor is on the model, not
    the tool). To explain the refusal the way conda's own conflict tree does, we surface that 2nd-order
    edge instead of naming a package the user never typed.

    We have no explicit "requested specs" here, only the solved link set -- but that is enough: within
    ``link_precs`` a package nothing else depends on is a de-facto root (what the user asked for), so a
    shortest depends-path from any root down to ``prec`` reconstructs the chain. BFS from ``prec`` up
    the reverse-depends edges reaches the nearest root first, giving the shortest, most legible chain.
    Returns ``[prec.name]`` when the floored package is itself a root (a directly-requested model).
    """
    by_name = {p.name: p for p in link_precs}
    # depended_by[x] = names of link packages that list x in their depends
    depended_by: dict[str, set[str]] = {}
    for p in link_precs:
        for dep in getattr(p, "depends", None) or ():
            depended_by.setdefault(_dep_name(dep), set()).add(p.name)

    def is_root(name: str) -> bool:
        return not depended_by.get(name)

    # BFS upward (child -> parents) tracking the path; stop at the first root reached.
    queue = deque([[prec.name]])
    seen = {prec.name}
    best: list[str] | None = None
    while queue:
        path = queue.popleft()
        head = path[0]
        if is_root(head):
            best = path
            break
        for parent in sorted(depended_by.get(head, ())):
            if parent not in seen:
                seen.add(parent)
                queue.append([parent, *path])
    chain = best or [prec.name]
    # Keep only names we can actually resolve to a prec (defensive; roots always resolve).
    return [n for n in chain if n in by_name] or [prec.name]


def _use_color() -> bool:
    """Mirror conda-libmamba-solver's own color rule so our tree matches conda's conflict tree.

    (see conda_libmamba_solver.mamba_utils.palettes_and_formats): ``NO_COLOR`` forces off, ``FORCE_COLOR``
    forces on, otherwise color only when both stdout and stdin are TTYs.
    """
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return sys.stdout.isatty() and sys.stdin.isatty()


# libmamba's conflict tree uses these exact glyphs; reuse them so the two displays read as one.
_TEE, _ELBOW, _PIPE, _GAP = "├─ ", "└─ ", "│  ", "   "
_RED, _BOLD, _RST = "\033[31m", "\033[1m", "\033[0m"


def _paint(text: str, code: str, color: bool) -> str:
    return f"{code}{text}{_RST}" if color else text


def _render_tree(violations, link_precs, have, color) -> str:
    """Render the floor violations as a libmamba-style ``├─ └─ │`` tree rooted at what was requested.

    Each top-level branch is a package the user requested; under it, the depends chain descends to the
    floored model, whose leaf carries the unmet ``__gpu_mem`` floor (painted red, as libmamba paints an
    unavailable node). A directly-requested model is its own single-node branch.
    """
    # Group violations by their requester chain so `conda install doc-summarizer whisper…` renders one
    # branch per requested package rather than a flat wall of models.
    branches: list[tuple[list[str], str, int]] = [
        (_requester_chain(prec, link_precs), f"{op}{n}", n)
        for prec, op, n in violations
    ]
    branches.sort(
        key=lambda b: (-b[2], b[0])
    )  # strictest floor first, then name for stability

    lines: list[str] = []
    for i, (chain, floor_str, _n) in enumerate(branches):
        last_branch = i == len(branches) - 1
        b_conn = _ELBOW if last_branch else _TEE
        b_cont = _GAP if last_branch else _PIPE
        # Walk the chain: every hop but the last is a "requires" edge; the final hop is the floored leaf.
        for depth, name in enumerate(chain):
            leaf = depth == len(chain) - 1
            connector = b_conn if depth == 0 else b_cont * depth + _ELBOW
            if leaf:
                node = _paint(f"{name} needs __gpu_mem {floor_str} GiB", _RED, color)
                mark = _paint("✗", _RED, color)
                lines.append(f"{connector}{node}  {mark} (have {have} GiB)")
            else:
                lines.append(f"{connector}{name} requires")
    return "\n".join(lines)


def check(link_precs, unlink_precs=()) -> str | None:
    """Return a human-readable refusal message if a to-link package's floor exceeds detected VRAM.

    The message is a libmamba-style ``├─ └─ │`` conflict tree (colored like conda's own, honoring
    ``NO_COLOR``/``FORCE_COLOR``/isatty), rooted at the package the user requested and descending to
    the floored model -- so a transitively-pulled floor (``conda install doc-summarizer`` -> the tuned
    model it depends on) reads as the 2nd-order dependency it is, not as a bare name never typed.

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

    color = _use_color()
    tree = _render_tree(violations, link_precs, have, color)
    # The class name (CondaModelMemoryError) is conda's printed prefix, so the message itself does not
    # repeat "conda-model". Keep "below the required floor" verbatim -- tests (F2g) and users key on it.
    header = _paint("refusing to install", _BOLD, color)
    return (
        f"{header}\n"
        f"detected GPU memory {have} GiB is below the required floor:\n\n"
        f"{tree}\n\n"
        "Set CONDA_OVERRIDE_GPU_MEM=<GiB> to resolve as if more VRAM were present "
        "(e.g. CI building an artifact for a larger deployment host), "
        "or CONDA_MODEL_NO_VRAM_GATE=1 to bypass the check entirely."
    )
