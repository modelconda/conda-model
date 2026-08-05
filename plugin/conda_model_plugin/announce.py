"""Read declarative fetch metadata from about-to-link packages.

The model package ships ``info/conda-model.json`` -- a small declarative marker naming the weights it
wants materialized (``model_id``, ``source_url``, ``source_sha256``, ``size_bytes``, ``filename``).
This module reads that file from each package that is about to be linked and returns the ones whose
weights are NOT yet in the shared cache (so a real, slow download will happen). The plugin uses that
list to (a) announce the download before it starts and (b) fetch it with a live progress bar.

The plugin stays fully GENERIC: it carries no per-model URL/sha; it learns everything from the
package's own metadata. A package with no ``info/conda-model.json`` contributes nothing here.
"""

from __future__ import annotations

import json
import os

from conda.core.package_cache_data import PackageCacheData

from . import fetch


def _metadata_for(prec) -> dict | None:
    """Return the parsed ``info/conda-model.json`` for a to-link PackageRecord, or None."""
    try:
        entry = PackageCacheData.get_entry_to_link(prec)
    except Exception:
        return None
    if entry is None:
        return None
    meta_path = os.path.join(entry.extracted_package_dir, "info", "conda-model.json")
    try:
        with open(meta_path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def pending_downloads(link_precs, root: str | None = None) -> list[dict]:
    """Fetch-metadata dicts for to-link packages whose weights are absent from the shared cache.

    Each dict is the package's ``info/conda-model.json`` verbatim (with ``source_sha256`` etc.).
    Only entries whose ``<sha>.gguf`` cache file does not yet exist are returned -- i.e. exactly the
    downloads that would otherwise happen (slowly, invisibly) in the post-link.
    """
    out: list[dict] = []
    for prec in link_precs or ():
        meta = _metadata_for(prec)
        if not meta:
            continue
        sha = meta.get("source_sha256")
        url = meta.get("source_url")
        if not sha or not url:
            continue
        if os.path.exists(fetch.cached_path(sha, root)):
            continue  # already cached -> no download, nothing to announce
        out.append(meta)
    return out
