"""Read declarative fetch metadata from about-to-link packages.

The model package ships one unified ``share/conda-model/*/conda-model.json`` pointer -- a small
manifest naming the weights it wants materialized (``model_id`` + a ``files[]`` list of
``{filename, source_url, source_sha256, size_bytes}``). This module reads that file from each package
that is about to be linked and returns the ones whose weights are NOT yet in the shared cache (so a
real, slow download will happen). The plugin uses that list to (a) announce the download before it
starts and (b) pre-warm the cache with a live progress bar. The extracted payload is available before
the package is linked, so prefetch and the run path consume the same bytes.

The plugin stays fully GENERIC: it carries no per-model URL/sha; it learns everything from the
package's own payload. A package without exactly one pointer contributes nothing here.
"""

from __future__ import annotations

import glob
import logging
import os
import stat

from conda.core.package_cache_data import PackageCacheData
from conda.exceptions import CondaError

from . import fetch

log = logging.getLogger(__name__)


def _metadata_for(prec) -> dict | None:
    """Return the sole payload pointer for a to-link PackageRecord, or None."""
    from conda_model_runtime.ensure import load_pointer

    try:
        entry = PackageCacheData.get_entry_to_link(prec)
    except (CondaError, OSError):
        log.debug(
            "conda-model: skipping unavailable package cache entry", exc_info=True
        )
        return None
    if entry is None:
        return None
    pointers = glob.glob(
        os.path.join(
            entry.extracted_package_dir,
            "share",
            "conda-model",
            "*",
            "conda-model.json",
        )
    )
    if len(pointers) != 1:
        return None
    try:
        return load_pointer(pointers[0])
    except (OSError, ValueError):
        log.debug("conda-model: skipping unavailable model pointer", exc_info=True)
        return None


def _size_matches(path: str, size_bytes: int) -> bool:
    try:
        entry = os.lstat(path)
    except FileNotFoundError:
        return False
    return stat.S_ISREG(entry.st_mode) and entry.st_size == size_bytes


def pending_downloads(
    link_precs, root: str | None = None, *, verify: bool = True
) -> list[dict]:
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
            if fetch.cache_is_owned(root):
                present = (
                    fetch.file_matches(cached, sha, f["size_bytes"])
                    if verify
                    else _size_matches(cached, f["size_bytes"])
                )
                if present:
                    continue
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
