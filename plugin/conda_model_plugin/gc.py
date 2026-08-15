"""Garbage-collect runtime-owned environment weights and shared cache entries.

The runtime fetches weights once into a marked content-addressed cache and normally hardlinks them
into each environment. This post-command fallback runs the same full environment and cache cleanup as
the runtime command after the model package's pre-unlink script performs environment-only cleanup.

The runtime owns the cleanup rules. This plugin module only supplies conda's selected cache path.
"""

from __future__ import annotations

from . import fetch


def sweep(prefix: str | None = None) -> list[str]:
    """Reap runtime-owned environment files, then unreferenced cache blobs."""
    from conda_model_runtime.gc import sweep as runtime_sweep

    return runtime_sweep(fetch._root(prefix))
