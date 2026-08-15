"""Read declarative fetch metadata from about-to-link packages.

The model package ships the unified ``info/conda-model.json`` pointer -- a small declarative manifest
naming the weights it wants materialized (``model_id`` + a ``files[]`` list of
``{filename, source_url, source_sha256, size_bytes}``). This module reads that file from each package
that is about to be linked and returns the ones whose weights are NOT yet in the shared cache (so a
real, slow download will happen). The plugin uses that list to (a) announce the download before it
starts and (b) pre-warm the cache with a live progress bar. (A copy of the same pointer also ships as
env content at ``share/conda-model/<id>/conda-model.json`` for the run path; this reads the ``info/``
copy because it is available at pre-transaction time, before the package is linked into the env.)

The plugin stays fully GENERIC: it carries no per-model URL/sha; it learns everything from the
package's own metadata. A package with no ``info/conda-model.json`` contributes nothing here.
"""

from __future__ import annotations

import os

from conda.core.package_cache_data import PackageCacheData

from . import fetch


def _metadata_for(prec) -> dict | None:
    """Return the parsed ``info/conda-model.json`` for a to-link PackageRecord, or None."""
    from conda_model_runtime.ensure import load_pointer

    try:
        entry = PackageCacheData.get_entry_to_link(prec)
    except Exception:
        return None
    if entry is None:
        return None
    meta_path = os.path.join(entry.extracted_package_dir, "info", "conda-model.json")
    try:
        return load_pointer(meta_path)
    except (OSError, ValueError):
        return None


def pending_downloads(link_precs, root: str | None = None) -> list[dict]:
    """Per-FILE fetch descriptors for to-link packages whose LFS weights are absent from the cache.

    Each returned dict is ``{model_id, filename, source_url, source_sha256, size_bytes}`` for one
    content-addressed file not yet in the shared cache.
    """
    out: list[dict] = []
    for prec in link_precs or ():
        meta = _metadata_for(prec)
        if not meta:
            continue
        mid = meta["model_id"]
        for f in meta["files"]:
            sha = f["source_sha256"]
            cached = fetch.cached_path(sha, root, f.get("filename"))
            if fetch.cache_is_owned(root) and fetch.file_matches(
                cached, sha, f["size_bytes"]
            ):
                continue  # already cached -> nothing to announce
            out.append(
                {
                    "model_id": mid,
                    "filename": f.get("filename"),
                    "source_url": f["source_url"],
                    "source_sha256": sha,
                    "size_bytes": f.get("size_bytes"),
                }
            )
    return out
