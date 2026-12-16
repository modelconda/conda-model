"""Conda plugin registration for conda-model.

This module is imported on every conda invocation. Keep registration cheap by
loading hook payloads and implementations only when conda calls each hook.
"""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

from conda.plugins import hookimpl

if TYPE_CHECKING:
    from collections.abc import Iterable

    from conda.models.records import PackageRecord
    from conda.plugins.types import (
        CondaPostCommand,
        CondaPostSolve,
        CondaPreTransactionAction,
        CondaSubcommand,
        CondaVirtualPackage,
    )

log = logging.getLogger(__name__)


@hookimpl
def conda_virtual_packages() -> Iterable[CondaVirtualPackage]:
    from conda.plugins.types import CondaVirtualPackage

    from .gpu_mem import detect_vram_gib

    version = detect_vram_gib()
    if version is not None:
        yield CondaVirtualPackage(name="gpu_mem", version=version, build=None)


def _vram_gate_post_solve(
    repodata_fn: str,
    unlink_precs: tuple[PackageRecord, ...],
    link_precs: tuple[PackageRecord, ...],
) -> None:
    """Refuse a solved model when its declared VRAM floor is unmet."""
    try:
        from .vram_gate import CondaModelMemoryError, check

        message = check(link_precs, unlink_precs)
    except Exception:
        log.warning(
            "conda-model: VRAM gate check failed, proceeding without it",
            exc_info=True,
        )
        return
    if message:
        raise CondaModelMemoryError(message)


@hookimpl
def conda_post_solves() -> Iterable[CondaPostSolve]:
    from conda.plugins.types import CondaPostSolve

    yield CondaPostSolve(
        name="conda-model-vram-gate",
        action=_vram_gate_post_solve,
    )


@hookimpl
def conda_pre_transaction_actions() -> Iterable[CondaPreTransactionAction]:
    from conda.plugins.types import CondaPreTransactionAction

    from .prefetch import PrefetchWeightsAction

    yield CondaPreTransactionAction(
        name="conda-model-prefetch-weights",
        action=PrefetchWeightsAction,
    )


def _gc_action(command: str) -> None:
    """Reclaim runtime-owned files after a package transaction."""
    from conda.base.context import context

    if context.dry_run:
        return
    try:
        from .gc import sweep

        reclaimed = sweep()
    except Exception:
        return
    if not context.quiet:
        for path in reclaimed:
            print(
                f"conda-model: reclaimed unreferenced cached weights {path}",
                file=sys.stderr,
            )


@hookimpl
def conda_post_commands() -> Iterable[CondaPostCommand]:
    from conda.plugins.types import CondaPostCommand

    yield CondaPostCommand(
        name="conda-model-cache-gc",
        action=_gc_action,
        run_for={"install", "remove", "uninstall", "update"},
    )


@hookimpl
def conda_subcommands() -> Iterable[CondaSubcommand]:
    from conda.plugins.types import CondaSubcommand

    from .subcommand import configure_parser, execute

    yield CondaSubcommand(
        name="model",
        summary="Discover, run, and inspect conda-model models (search/run/decide/chat/serve/list/info)",
        action=execute,
        configure_parser=configure_parser,
    )
