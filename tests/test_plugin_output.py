"""Keep optional install hooks compatible with conda output and execution modes."""

from __future__ import annotations

import hashlib
import importlib
import io
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from conda_model_plugin import _gc_action, announce, fetch, gc, prefetch
from conda_model_runtime import fetch as runtime_fetch

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def hook_context(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    context = SimpleNamespace(offline=False, quiet=False, json=False, dry_run=False)
    monkeypatch.setattr(prefetch, "context", context, raising=False)
    context_module = importlib.import_module("conda.base.context")
    monkeypatch.setattr(context_module, "context", context)
    monkeypatch.delenv("CONDA_MODEL_NO_PREFETCH", raising=False)
    return context


@pytest.fixture
def prefetch_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[tuple[object, ...], dict[str, object]]]:
    descriptor: dict[str, str | int] = {
        "model_id": "example-model",
        "filename": "model.gguf",
        "source_url": "https://example.invalid/model.gguf",
        "source_sha256": "a" * 64,
        "size_bytes": 8,
    }
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    monkeypatch.setattr(announce, "pending_downloads", lambda *args: [descriptor])

    def download(*args: object, **kwargs: object) -> str:
        calls.append((args, kwargs))
        return "/cache/model.gguf"

    monkeypatch.setattr(fetch, "download_to_cache", download)
    return calls


@pytest.mark.parametrize("json", [False, True], ids=["human", "json"])
@pytest.mark.parametrize("quiet", [False, True], ids=["visible", "quiet"])
def test_prefetch_notices_and_progress_follow_output_settings(
    hook_context: SimpleNamespace,
    prefetch_downloads: list[tuple[tuple[object, ...], dict[str, object]]],
    capsys: pytest.CaptureFixture[str],
    json: bool,
    quiet: bool,
) -> None:
    hook_context.json = json
    hook_context.quiet = quiet
    action = prefetch.PrefetchWeightsAction(target_prefix="/target", link_precs=[])

    action.execute()

    args, kwargs = prefetch_downloads[0]
    assert args[0] == "https://example.invalid/model.gguf"
    assert kwargs["root"] == "/target"
    assert kwargs.get("progress", True) is (not quiet)
    output = capsys.readouterr()
    assert output.out == ""
    assert ("downloading" in output.err) is (not quiet)


def test_offline_prefetch_does_not_download(
    hook_context: SimpleNamespace,
    prefetch_downloads: list[tuple[tuple[object, ...], dict[str, object]]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    hook_context.offline = True
    action = prefetch.PrefetchWeightsAction(target_prefix="/target", link_precs=[])

    action.execute()

    assert not prefetch_downloads
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("json", [False, True], ids=["human", "json"])
@pytest.mark.parametrize("quiet", [False, True], ids=["visible", "quiet"])
def test_gc_notices_follow_output_settings(
    hook_context: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    json: bool,
    quiet: bool,
) -> None:
    hook_context.json = json
    hook_context.quiet = quiet
    monkeypatch.setattr(gc, "sweep", lambda: ["stale-weight"])

    _gc_action("install")

    output = capsys.readouterr()
    assert output.out == ""
    assert ("reclaimed" in output.err) is (not quiet)


def test_dry_run_does_not_sweep_cache(
    hook_context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook_context.dry_run = True
    calls: list[str] = []
    monkeypatch.setattr(gc, "sweep", lambda: calls.append("sweep") or [])

    _gc_action("install")

    assert not calls


@pytest.mark.parametrize("progress", [False, True], ids=["quiet", "visible"])
def test_runtime_download_can_disable_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    progress: bool,
) -> None:
    payload = b"example weights"
    checksum = hashlib.sha256(payload).hexdigest()
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        runtime_fetch.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(payload),
    )
    monkeypatch.setattr(runtime_fetch, "_render_bar", lambda *args: calls.append(args))

    runtime_fetch.download_to_cache(
        "https://example.invalid/model.gguf",
        checksum,
        len(payload),
        str(tmp_path),
        "model.gguf",
        progress=progress,
    )

    assert bool(calls) is progress
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == ("\n" if progress else "")
