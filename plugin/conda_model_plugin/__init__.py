"""conda-model POC plugin.

Registers FOUR conda plugin hooks (plugin-only, NO core patch — see 03_conda_capability_audit.md):

  * ``conda_virtual_packages``        -> ``__gpu_mem``   (custom VRAM virtual package; RESOLUTION)
  * ``conda_pre_transaction_actions`` -> weights prefetch (live progress bar; UX/PERF)
  * ``conda_post_commands``           -> cache GC        (reclaim unreferenced weights; HYGIENE)
  * ``conda_subcommands``             -> ``conda model`` (stateless run/list/info; RUN DX)

Resolution, install, and hardware gating — pulling an engine with a model, refusing on incapable
hardware, hardware-appropriate variant selection — are done by the *stock* libmamba solver over
ordinary conda packages, needing none of this plugin. There is no install/resolve ``conda model``
subcommand: an earlier draft had one for "auto-resolve the engine," but that turned out to be
expressible declaratively via standard multi-build packages (ship two builds of a model, each with
different constraints; the solver picks the satisfiable one).

The ``conda model`` subcommand that DOES exist is the stateless run/introspect DX verb (subcommand.py)
that BACKLOG.md / 09_why_conda_model.md left open: ``run`` reads the ``conda-model.json`` handoff
pointer, resolves a model NAME -> weights path (materializing weights lazily via
``conda_model_runtime.ensure_weights``), dispatches on the pointer's ``engine``, and hands off to the
engine's own binary (``llama-run``) — no reimplemented inference, no install/resolve path.
As a base-loaded subcommand it needs no ``conda activate`` (unlike the activation hook it replaced).

The one thing stock conda genuinely cannot do is express GPU memory as a solvable fact. That gap —
and only that gap — is what the virtual-package hook closes. ``__gpu_mem`` is reported per platform:
discrete VRAM via NVML on NVIDIA, Metal ``recommendedMaxWorkingSetSize`` on Apple Silicon (gpu_mem.py).

The pre-transaction hook is scoped to UX/PERFORMANCE, not resolution: weights are materialized lazily
on the RUN path by ``conda_model_runtime.ensure_weights`` (check-first, works under conda AND pixi), so
they need not download during a transaction at all. But when they DO, this hook pre-warms the shared
cache in conda's own process (live stdout) BEFORE link, so a multi-minute download shows a real
progress bar instead of looking like a silent hang. It only pre-populates the cache; ``ensure_weights``
stays the owner of "make weights usable in this env" and, being check-first, is a no-op for anything
this hook already fetched (both write the same sha-named cache file atomically). Strictly optional and
best-effort: it never aborts a transaction, and ``CONDA_MODEL_NO_PREFETCH`` skips it entirely (offline /
any error / plugin absent -> the first run fetches instead). See fetch.py / announce.py.

The GC hook is scoped to cache HYGIENE, not resolution: the model package fetches weights once into a
shared content-addressed cache and hardlinks them per-env; this hook sweeps cache entries whose
hardlink count fell to 1 (== unreferenced) after a remove (see gc.py). It is generic (no per-model
knowledge) and idempotent, so it also backstops any pre-unlink that did not run.
"""

from __future__ import annotations

import os

from conda import plugins
from conda.core.path_actions import Action

from . import announce, fetch, gc, gpu_mem, search, subcommand  # noqa: F401  (search used via subcommand)


@plugins.hookimpl
def conda_virtual_packages():
    version = gpu_mem.detect_vram_gib()
    if version is None:
        # No detectable GPU memory -> do NOT export the record. Any `- __gpu_mem >=N`
        # spec then becomes unsatisfiable and the solver refuses (honest failure).
        return
    yield plugins.CondaVirtualPackage(name="gpu_mem", version=version, build=None)


class PrefetchWeightsAction(Action):
    """Pre-transaction action: OPTIONALLY pre-warm the shared weights cache with a live bar.

    Runs BEFORE link, in conda's process (live stdout). For each about-to-link package that declares
    ``info/conda-model.json`` and whose weights are not yet cached, it announces the download and
    streams it into the shared cache. This is a pure UX pre-warm: weights are materialized on the run
    path by ``ensure_weights`` regardless, so any failure here is swallowed and the first run fetches
    instead. Strictly best-effort; ``CONDA_MODEL_NO_PREFETCH`` disables it.
    """

    def verify(self) -> Exception | None:
        self._verified = True
        return None

    def execute(self) -> None:
        # Escape hatch: skip the live pre-warm entirely and let the first run fetch instead. Doubles
        # as the way to exercise the "plugin absent" path without uninstalling the plugin (which
        # would also disable the libmamba solver under CONDA_NO_PLUGINS).
        if os.environ.get("CONDA_MODEL_NO_PREFETCH"):
            return
        try:
            pending = announce.pending_downloads(self.link_precs)
        except Exception:
            return  # never let discovery failures abort a transaction
        for f in pending:
            size = int(f.get("size_bytes") or 0)
            size_note = f" ({fetch._fmt_size(size)})" if size else ""
            fname = f.get("filename") or "weights"
            # Lead with a newline to break off conda's "Executing transaction" spinner so the live bar
            # below owns its own row. This only pre-warms the shared cache; the first `conda model run`
            # (via ensure_weights) hardlinks it into the env and is a no-op on the download.
            print(f"\nconda-model: downloading {f.get('model_id', '?')} weights — {fname}{size_note}")
            try:
                fetch.download_to_cache(
                    f["source_url"],
                    f["source_sha256"],
                    size,
                    filename=f.get("filename"),
                )
            except Exception:
                # Any unexpected error -> leave it for the run-path ensure_weights fetch. Do not raise.
                continue

    def reverse(self) -> None:
        pass  # execute() never raises; nothing to undo

    def cleanup(self) -> None:
        pass


@plugins.hookimpl
def conda_pre_transaction_actions():
    yield plugins.types.CondaPreTransactionAction(
        name="conda-model-prefetch-weights",
        action=PrefetchWeightsAction,
    )


def _gc_action(command: str) -> None:
    # Runs after `remove`/`uninstall`. Reclaim shared-cache weights no env links anymore. Best-effort:
    # never raise out of a post-command hook (that would surface as a spurious command failure).
    try:
        reclaimed = gc.sweep()
    except Exception:
        return
    for path in reclaimed:
        print(f"conda-model: reclaimed unreferenced cached weights {path}")


@plugins.hookimpl
def conda_post_commands():
    yield plugins.types.CondaPostCommand(
        name="conda-model-cache-gc",
        action=_gc_action,
        run_for={"remove", "uninstall"},
    )


@plugins.hookimpl
def conda_subcommands():
    yield plugins.CondaSubcommand(
        name="model",
        summary="Discover, run, and inspect conda-model models (search/run/chat/serve/list/info)",
        action=subcommand.execute,
        configure_parser=subcommand.configure_parser,
    )
