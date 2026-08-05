"""Garbage-collect unreferenced weights from the shared conda-model cache.

The model package fetches weights ONCE into a global content-addressed cache
(``$ROOT/conda-model-cache/<sha256>.gguf``) and HARDLINKS them into each env, so the file's
hardlink count is its reference count: cache entry (1) + one per env that links it. On uninstall the
package's pre-unlink removes that env's link, dropping the count. This sweep deletes any cache file
whose link count has fallen to 1 -- i.e. only the cache itself still points at it, so no environment
references it and it is safe to reclaim.

Using ``st_nlink`` as the refcount means there is no separate refcount database to keep in sync: the
filesystem is the source of truth, and even a hardlink created outside our machinery is counted
correctly.
"""

from __future__ import annotations

import os

from . import fetch


def sweep() -> list[str]:
    """Delete cache files with link count <= 1 (unreferenced). Returns the paths reclaimed."""
    cache = fetch.cache_dir()
    reclaimed: list[str] = []
    try:
        entries = os.listdir(cache)
    except FileNotFoundError:
        return reclaimed
    for name in entries:
        if not name.endswith(".gguf"):
            continue  # leave *.partial and anything unexpected alone
        path = os.path.join(cache, name)
        try:
            if os.stat(path).st_nlink <= 1:
                os.remove(path)
                reclaimed.append(path)
        except OSError:
            # Racing installs / permission issues -> skip; a later sweep will catch it.
            continue
    return reclaimed
