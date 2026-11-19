"""Keep optional install hooks compatible with conda output and execution modes."""

from __future__ import annotations

import hashlib
import importlib
import io
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from conda.exceptions import CondaError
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
    monkeypatch.delenv("CONDA_MODEL_PREFETCH", raising=False)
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
    monkeypatch.setattr(
        announce, "pending_downloads", lambda *args, **kwargs: [descriptor]
    )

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
    monkeypatch: pytest.MonkeyPatch,
    json: bool,
    quiet: bool,
) -> None:
    monkeypatch.setenv("CONDA_MODEL_PREFETCH", "1")
    hook_context.json = json
    hook_context.quiet = quiet
    action = prefetch.PrefetchWeightsAction(target_prefix="/target", link_precs=[])

    action.execute()

    args, kwargs = prefetch_downloads[0]
    assert args[0] == "https://example.invalid/model.gguf"
    assert kwargs["root"] == "/target"
    assert kwargs["progress"] is (not quiet)
    output = capsys.readouterr()
    assert output.out == ""
    assert ("downloading" in output.err) is (not quiet)


@pytest.mark.parametrize("opted_in", [False, True])
def test_offline_prefetch_does_not_download(
    hook_context: SimpleNamespace,
    prefetch_downloads: list[tuple[tuple[object, ...], dict[str, object]]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    opted_in: bool,
) -> None:
    hook_context.offline = True
    if opted_in:
        monkeypatch.setenv("CONDA_MODEL_PREFETCH", "1")
    monkeypatch.setattr(
        announce,
        "pending_downloads",
        lambda *args, **kwargs: pytest.fail(
            "offline installs must not inspect weights"
        ),
    )
    action = prefetch.PrefetchWeightsAction(target_prefix="/target", link_precs=[])

    action.execute()

    assert not prefetch_downloads
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("json", [False, True], ids=["human", "json"])
@pytest.mark.parametrize("quiet", [False, True], ids=["visible", "quiet"])
def test_default_install_notices_follow_output_settings_without_downloading(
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

    assert not prefetch_downloads
    output = capsys.readouterr()
    assert output.out == ""
    if quiet:
        assert output.err == ""
    else:
        assert "example-model weights" in output.err
        assert "will download on first use" in output.err
        assert 'run "conda model fetch example-model"' in output.err
        assert "CONDA_MODEL_PREFETCH=1 to fetch during install" in output.err
        assert "downloading" not in output.err


@pytest.mark.parametrize("value", ["", "0", "true", "yes", "01", " 1", "1 ", "2"])
def test_prefetch_requires_exact_opt_in(
    hook_context: SimpleNamespace,
    prefetch_downloads: list[tuple[tuple[object, ...], dict[str, object]]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    monkeypatch.setenv("CONDA_MODEL_PREFETCH", value)
    action = prefetch.PrefetchWeightsAction(target_prefix="/target", link_precs=[])

    action.execute()

    assert not prefetch_downloads
    assert "will download on first use" in capsys.readouterr().err


@pytest.mark.parametrize("opted_in", [False, True])
def test_prefetch_uses_verification_only_when_opted_in(
    hook_context: SimpleNamespace,
    prefetch_downloads: list[tuple[tuple[object, ...], dict[str, object]]],
    monkeypatch: pytest.MonkeyPatch,
    opted_in: bool,
) -> None:
    calls = []
    if opted_in:
        monkeypatch.setenv("CONDA_MODEL_PREFETCH", "1")

    def pending(link_precs, root, *, verify=True):
        calls.append((link_precs, root, verify))
        return []

    monkeypatch.setattr(announce, "pending_downloads", pending)
    action = prefetch.PrefetchWeightsAction(target_prefix="/target", link_precs=[])

    action.execute()

    assert calls == [([], "/target", opted_in)]
    assert not prefetch_downloads


@pytest.mark.parametrize("quiet", [False, True])
def test_default_install_reports_one_notice_per_model(
    hook_context: SimpleNamespace,
    prefetch_downloads: list[tuple[tuple[object, ...], dict[str, object]]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    quiet: bool,
) -> None:
    hook_context.quiet = quiet
    pending = [
        {"model_id": "first-model", "size_bytes": 1024**3},
        {"model_id": "second-model", "size_bytes": 2 * 1024**3},
        {"model_id": "first-model", "size_bytes": 512 * 1024**2},
    ]
    monkeypatch.setattr(announce, "pending_downloads", lambda *args, **kwargs: pending)
    action = prefetch.PrefetchWeightsAction(target_prefix="/target", link_precs=[])

    action.execute()

    assert not prefetch_downloads
    output = capsys.readouterr()
    assert output.out == ""
    if quiet:
        assert output.err == ""
    else:
        assert output.err.count("will download on first use") == 2
        assert "first-model weights (1.5 GB)" in output.err
        assert "second-model weights (2.0 GB)" in output.err


@pytest.mark.parametrize("quiet", [False, True])
def test_default_install_without_pending_files_is_silent(
    hook_context: SimpleNamespace,
    prefetch_downloads: list[tuple[tuple[object, ...], dict[str, object]]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    quiet: bool,
) -> None:
    hook_context.quiet = quiet
    monkeypatch.setattr(announce, "pending_downloads", lambda *args, **kwargs: [])
    action = prefetch.PrefetchWeightsAction(target_prefix="/target", link_precs=[])

    action.execute()

    assert not prefetch_downloads
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("opted_in", [False, True])
def test_optional_pending_failure_is_logged_without_user_output(
    hook_context: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    opted_in: bool,
) -> None:
    if opted_in:
        monkeypatch.setenv("CONDA_MODEL_PREFETCH", "1")

    def fail_pending(*args, **kwargs):
        raise RuntimeError("unexpected pending failure")

    monkeypatch.setattr(announce, "pending_downloads", fail_pending)
    action = prefetch.PrefetchWeightsAction(target_prefix="/target", link_precs=[])

    with caplog.at_level(logging.DEBUG, logger=prefetch.__name__):
        assert action.execute() is None

    assert capsys.readouterr() == ("", "")
    assert len(caplog.records) == 1
    assert caplog.records[0].exc_info is not None


@pytest.mark.parametrize(
    "failure_type", [RuntimeError, runtime_fetch.ModelMaterializationError]
)
def test_optional_download_failure_is_logged_and_remaining_files_are_prefetched(
    hook_context: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    failure_type: type[Exception],
) -> None:
    hook_context.quiet = True
    monkeypatch.setenv("CONDA_MODEL_PREFETCH", "1")
    descriptors = [
        {
            "model_id": "example-model",
            "filename": filename,
            "source_url": f"https://example.invalid/{filename}",
            "source_sha256": "a" * 64,
            "size_bytes": 8,
        }
        for filename in ("first.gguf", "second.gguf")
    ]
    monkeypatch.setattr(
        announce, "pending_downloads", lambda *args, **kwargs: descriptors
    )
    calls = []

    def download(*args, **kwargs):
        calls.append(kwargs["filename"])
        if len(calls) == 1:
            raise failure_type("optional download failed")
        return "/cache/second.gguf"

    monkeypatch.setattr(fetch, "download_to_cache", download)
    action = prefetch.PrefetchWeightsAction(target_prefix="/target", link_precs=[])

    with caplog.at_level(logging.DEBUG, logger=prefetch.__name__):
        assert action.execute() is None

    assert calls == ["first.gguf", "second.gguf"]
    assert capsys.readouterr() == ("", "")
    assert len(caplog.records) == 1
    assert caplog.records[0].exc_info is not None


@pytest.mark.parametrize(
    ("stage", "failure_type"),
    [
        ("cache", CondaError),
        ("cache", OSError),
        ("pointer", OSError),
        ("pointer", ValueError),
        ("cache", RuntimeError),
        ("pointer", RuntimeError),
    ],
)
def test_optional_metadata_failure_is_logged_without_user_output(
    hook_context: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    stage: str,
    failure_type: type[Exception],
) -> None:
    from conda.core.package_cache_data import PackageCacheData
    from conda_model_runtime import ensure

    def fail_metadata(*args, **kwargs):
        raise failure_type("metadata failure")

    if stage == "cache":
        monkeypatch.setattr(PackageCacheData, "get_entry_to_link", fail_metadata)
    else:
        monkeypatch.setattr(
            PackageCacheData,
            "get_entry_to_link",
            lambda _prec: SimpleNamespace(extracted_package_dir="/package"),
        )
        monkeypatch.setattr(announce.glob, "glob", lambda _pattern: ["/pointer.json"])
        monkeypatch.setattr(ensure, "load_pointer", fail_metadata)
    action = prefetch.PrefetchWeightsAction(
        target_prefix="/target", link_precs=[object()]
    )

    with caplog.at_level(logging.DEBUG, logger="conda_model_plugin"):
        assert action.execute() is None

    assert capsys.readouterr() == ("", "")
    assert len(caplog.records) == 1
    assert caplog.records[0].exc_info is not None
    assert caplog.records[0].name == (
        prefetch.__name__ if failure_type is RuntimeError else announce.__name__
    )


@pytest.mark.parametrize("failure_type", [KeyboardInterrupt, SystemExit])
def test_optional_action_does_not_swallow_process_interruptions(
    hook_context: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    failure_type: type[BaseException],
) -> None:
    def interrupted(*args, **kwargs):
        raise failure_type()

    monkeypatch.setattr(announce, "pending_downloads", interrupted)
    action = prefetch.PrefetchWeightsAction(target_prefix="/target", link_precs=[])

    with pytest.raises(failure_type):
        action.execute()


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
