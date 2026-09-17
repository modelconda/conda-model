"""Optional pre-transaction weight prefetch action."""

from __future__ import annotations

import os
import sys

from conda.base.context import context
from conda.core.path_actions import Action


class PrefetchWeightsAction(Action):
    """Pre-warm the shared cache without making transactions depend on it."""

    def verify(self) -> Exception | None:
        self._verified = True
        return None

    def execute(self) -> None:
        if context.offline or os.environ.get("CONDA_MODEL_NO_PREFETCH"):
            return

        try:
            from . import announce, fetch

            pending = announce.pending_downloads(self.link_precs, self.target_prefix)
        except Exception:
            return

        for descriptor in pending:
            size = int(descriptor.get("size_bytes") or 0)
            size_note = f" ({fetch._fmt_size(size)})" if size else ""
            filename = descriptor.get("filename") or "weights"
            if not context.quiet:
                print(
                    "\nconda-model: downloading "
                    f"{descriptor.get('model_id', '?')} weights — {filename}{size_note}",
                    file=sys.stderr,
                )
            try:
                fetch.download_to_cache(
                    descriptor["source_url"],
                    descriptor["source_sha256"],
                    size,
                    root=self.target_prefix,
                    filename=descriptor.get("filename"),
                    progress=not context.quiet,
                )
            except Exception:
                continue

    def reverse(self) -> None:
        pass

    def cleanup(self) -> None:
        pass
