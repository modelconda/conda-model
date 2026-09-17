"""Shared cache paths + streaming download -- a THIN SHIM over ``conda_model_runtime``.

This used to carry its own copy of the atomic-download core (duplicated with the model post-link).
Both duplications are gone: the ONE implementation now lives in the conda-free ``conda_model_runtime``
package (which every engine depends on, so it is always importable alongside this plugin). This module
re-exports that implementation, supplying the plugin's ONE legitimate conda coupling -- conda's
target prefix -- so plugin callers keep their zero-argument ergonomics
(``cache_dir()``, ``download_to_cache(url, sha, size, filename=...)``) while the bytes path,
sha-verification, and cache-naming are single-sourced.

Why the plugin bothers fetching at all: a post-link's stdout is captured by conda and flushed only
after it exits, so it can never show a live progress bar. The plugin's pre-transaction action runs in
conda's own process (live stdout) and pre-warms the shared cache; the run-path ``ensure_weights`` (also
from the runtime package) is the check-first fallback/primary that materializes into the env.
"""

from __future__ import annotations

from conda.base.context import context
from conda_model_runtime import fetch as _rt_fetch
from conda_model_runtime import paths as _rt_paths

# Re-export the formatting helpers verbatim (used by __init__/announce for the "downloading …" line).
_fmt_size = _rt_fetch._fmt_size
_fmt_eta = _rt_fetch._fmt_eta
_suffix = _rt_paths._suffix
file_matches = _rt_fetch.file_matches


def _root(root: str | None) -> str:
    """Resolve the prefix whose cache is used: an explicit target wins."""
    return root or context.target_prefix or context.root_prefix


def cache_dir(root: str | None = None) -> str:
    """Content-addressed weights cache for the selected target prefix."""
    return _rt_paths.cache_dir(_root(root))


def cached_path(
    sha256: str, root: str | None = None, filename: str | None = None
) -> str:
    """Absolute path of the cache entry for ``sha256`` (the sha IS the identity/integrity check)."""
    return _rt_paths.cached_path(sha256, _root(root), filename)


def cache_is_owned(root: str | None = None) -> bool:
    """Whether the selected cache carries the runtime ownership marker."""
    return _rt_paths.cache_is_owned_path(cache_dir(root))


def download_to_cache(
    url: str,
    sha256: str,
    size_bytes: int,
    root: str | None = None,
    filename: str | None = None,
    *,
    progress: bool = True,
) -> str:
    """Stream ``url`` into the cache with a live bar; verify sha256; atomic move into place.

    Returns the verified cache path or raises ``ModelMaterializationError``. Optional prefetch catches
    that error and leaves strict materialization to the first explicit fetch or run.
    """
    return _rt_fetch.download_to_cache(
        url, sha256, size_bytes, _root(root), filename, progress=progress
    )
