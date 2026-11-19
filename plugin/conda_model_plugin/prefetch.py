"""Optional pre-transaction weight prefetch action."""

from __future__ import annotations

import logging
import os
import sys

from conda.base.context import context
from conda.core.path_actions import Action

log = logging.getLogger(__name__)


class PrefetchWeightsAction(Action):
    """Pre-warm the shared cache without making transactions depend on it."""

    def verify(self) -> Exception | None:
        self._verified = True
        return None

    def execute(self) -> None:
        try:
            if context.offline:
                return
            opted_in = os.environ.get("CONDA_MODEL_PREFETCH") == "1"
            if not opted_in and context.quiet:
                return

            from . import announce, fetch

            pending = announce.pending_downloads(
                self.link_precs, self.target_prefix, verify=opted_in
            )
            if not opted_in:
                sizes: dict[str, int] = {}
                for descriptor in pending:
                    model_id = descriptor["model_id"]
                    sizes[model_id] = sizes.get(model_id, 0) + int(
                        descriptor.get("size_bytes") or 0
                    )
                for model_id, size in sizes.items():
                    size_note = f" ({fetch._fmt_size(size)})" if size else ""
                    print(
                        f"\nconda-model: {model_id} weights{size_note} will download "
                        f'on first use; run "conda model fetch {model_id}" or set '
                        "CONDA_MODEL_PREFETCH=1 to fetch during install",
                        file=sys.stderr,
                    )
                return

            for descriptor in pending:
                try:
                    size = int(descriptor.get("size_bytes") or 0)
                    size_note = f" ({fetch._fmt_size(size)})" if size else ""
                    filename = descriptor.get("filename") or "weights"
                    if not context.quiet:
                        print(
                            "\nconda-model: downloading "
                            f"{descriptor.get('model_id', '?')} weights — {filename}{size_note}",
                            file=sys.stderr,
                        )
                    fetch.download_to_cache(
                        descriptor["source_url"],
                        descriptor["source_sha256"],
                        size,
                        root=self.target_prefix,
                        filename=descriptor.get("filename"),
                        progress=not context.quiet,
                    )
                except Exception:
                    log.debug(
                        "conda-model: skipping failed optional prefetch", exc_info=True
                    )
        except Exception:
            log.debug("conda-model: skipping optional weight action", exc_info=True)

    def reverse(self) -> None:
        pass

    def cleanup(self) -> None:
        pass
