"""Shared cache paths + a streaming weights download with a live progress bar.

This is the plugin's copy of the ONE step that also lives in the model package's post-link: fetch
the weights into the global content-addressed cache. The duplication is deliberate and bounded --
both use identical atomic discipline (download to ``<sha>.gguf.partial`` -> verify sha256 -> atomic
``mv``) and the same sha-named target, so they cannot disagree on what "cached" means. Everything
downstream (hardlink into env, pointer, GC) stays single-sourced in the post-link/plugin GC.

Why the plugin bothers: a post-link's stdout is captured by conda and flushed only after it exits,
so it can never show a live progress bar. This runs in conda's own process (a pre-transaction
action) with live stdout, so it CAN. Stdlib ``urllib`` only -- no new plugin dependency.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import urllib.request

from conda.base.context import context


def cache_dir(root: str | None = None) -> str:
    """Global content-addressed weights cache. Defaults to the conda root prefix."""
    return os.path.join(root or context.root_prefix, "conda-model-cache")


def _suffix(filename: str | None) -> str:
    """Cosmetic LAST-extension kept on the cache entry (content-addressing is by sha; the ext just
    aids debugging). Must match the post-link's ``.${FN##*.}`` so plugin and sh agree on cache names.
    ``model.safetensors`` -> ``.safetensors``; ``...q4_k_m.gguf`` -> ``.gguf``; dotless -> empty."""
    if not filename:
        return ".gguf"  # back-compat default for legacy single-GGUF callers
    ext = os.path.splitext(os.path.basename(filename))[1]
    return ext  # e.g. ".gguf", ".safetensors"; "" when there is no extension


def cached_path(sha256: str, root: str | None = None, filename: str | None = None) -> str:
    """Absolute path of the cache entry for ``sha256`` (filename IS the integrity check).

    ``filename`` only supplies a cosmetic suffix; the sha is the identity. Omitting it keeps the
    historical ``<sha>.gguf`` name so existing single-GGUF caches still resolve.
    """
    return os.path.join(cache_dir(root), f"{sha256}{_suffix(filename)}")


_MB = 1024 * 1024
_GB = 1024 * _MB


def _fmt_size(n: float) -> str:
    """Human byte count: GB with one decimal at >=1 GB, else whole MB (matches the download scale)."""
    if n >= _GB:
        return f"{n / _GB:.1f} GB"
    return f"{n / _MB:.0f} MB"


def _fmt_eta(seconds: float) -> str:
    """Compact ETA: ~Ns under a minute, ~NmNNs otherwise."""
    seconds = int(seconds)
    if seconds < 60:
        return f"~{seconds}s"
    return f"~{seconds // 60}m{seconds % 60:02d}s"


def _render_bar(done: int, total: int, elapsed: float = 0.0, width: int = 28) -> None:
    # Single carriage-returned line so it updates in place; \r keeps it on one row. We pad with two
    # trailing spaces + \r-overwrite so a shrinking line (e.g. ETA "~9s" after "~1m03s") leaves no
    # stale characters behind.
    rate = (done / elapsed) if elapsed > 0 else 0.0
    speed = f"{_fmt_size(rate)}/s" if rate > 0 else ""
    if total > 0:
        frac = min(1.0, done / total)
        filled = int(frac * width)
        bar = "#" * filled + "-" * (width - filled)
        eta = _fmt_eta((total - done) / rate) if rate > 0 and done < total else ""
        tail = "   ".join(x for x in (speed, eta) if x)
        line = (f"  [{bar}] {frac * 100:4.0f}%  {_fmt_size(done)}/{_fmt_size(total)}"
                + (f"   {tail}" if tail else ""))
    else:  # unknown length -> just show bytes so far (+ speed if known)
        line = f"  {_fmt_size(done)}" + (f"   {speed}" if speed else "")
    sys.stdout.write("\r" + line + "  ")
    sys.stdout.flush()


def download_to_cache(url: str, sha256: str, size_bytes: int, root: str | None = None,
                      filename: str | None = None) -> str | None:
    """Stream ``url`` into the cache with a live bar; verify sha256; atomic move into place.

    Returns the final cache path on success, or ``None`` on any failure (network, sha mismatch) --
    the caller treats this as best-effort and lets the post-link fallback handle materialization.
    ``filename`` only supplies the cache entry's cosmetic suffix (identity is the sha).
    """
    dest = cached_path(sha256, root, filename)
    if os.path.exists(dest):
        return dest  # already cached -- nothing to do
    os.makedirs(cache_dir(root), exist_ok=True)
    tmp = f"{dest}.partial.{os.getpid()}"

    h = hashlib.sha256()
    done = 0
    total = size_bytes if size_bytes and size_bytes > 0 else 0
    start = time.monotonic()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "conda-model-plugin"})
        with urllib.request.urlopen(req, timeout=30) as resp, open(tmp, "wb") as out:
            if not total:
                try:
                    total = int(resp.headers.get("Content-Length") or 0)
                except (TypeError, ValueError):
                    total = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                _render_bar(done, total, time.monotonic() - start)
        sys.stdout.write("\n")
        sys.stdout.flush()

        got = h.hexdigest()
        if got != sha256:
            print(f"conda-model: weights sha256 mismatch (expected {sha256}, got {got}); discarding")
            _quiet_remove(tmp)
            return None
        os.replace(tmp, dest)  # atomic within the cache filesystem
        return dest
    except Exception as exc:  # network down, timeout, disk -- best-effort, never abort the transaction
        sys.stdout.write("\n")
        sys.stdout.flush()
        print(f"conda-model: weights prefetch skipped ({type(exc).__name__}); post-link will handle it")
        _quiet_remove(tmp)
        return None


def _quiet_remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
