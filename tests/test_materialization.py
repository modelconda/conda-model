import io
import json
import os
import time
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from conda_model_core import fetch, gc, paths

from conda_model import announce, subcommand
from conda_model import (
    fetch as plugin_fetch,
)
from conda_model import gc as plugin_gc
from conda_model.prefetch import PrefetchWeightsAction
from tests.helpers import file_entry as _file
from tests.helpers import pointer as _pointer


def _installed_pointer(tmp_path: Path, pointer: dict) -> tuple[Path, Path, Path]:
    prefix = tmp_path / "prefix"
    model_dir = prefix / "share" / "conda-model" / pointer["model_id"]
    pointer_path = model_dir / "conda-model.json"
    model_dir.mkdir(parents=True)
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
    return prefix, model_dir, pointer_path


def _write_package_record(prefix: Path, *relative_paths: str) -> None:
    metadata = prefix / "conda-meta"
    metadata.mkdir()
    (metadata / "payload-1.0-0.json").write_text(
        json.dumps({"files": list(relative_paths)}), encoding="utf-8"
    )


def _response(payload: bytes) -> io.BytesIO:
    return io.BytesIO(payload)


def _count_hashes(monkeypatch) -> list[str]:
    """Record every full hash ``fetch.file_verified`` performs."""
    real = fetch.verified_stat
    calls: list[str] = []

    def counted(path, digest, size, **kwargs):
        calls.append(path)
        return real(path, digest, size, **kwargs)

    monkeypatch.setattr(fetch, "verified_stat", counted)
    return calls


def _two_file_model(tmp_path):
    payloads = [b"first", b"second"]
    pointer = _pointer(
        [_file("first.gguf", payloads[0]), _file("second.gguf", payloads[1])]
    )
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    for file, payload in zip(pointer["files"], payloads, strict=True):
        (model_dir / file["filename"]).write_bytes(payload)
    return pointer, prefix, model_dir, pointer_path


def _stamped_file(tmp_path, payload=b"verified"):
    prefix = str(tmp_path / "prefix")
    path = tmp_path / "model.gguf"
    path.write_bytes(payload)
    old = 1_000_000_000 * 10**9
    os.utime(path, ns=(old, old))  # a distinct mtime, so any later write moves it
    digest = sha256(payload).hexdigest()
    assert fetch.file_verified(str(path), digest, len(payload), prefix)
    time.sleep(0.05)  # step past a coarse filesystem timestamp tick
    return prefix, path, digest


def _rewrite_same_bytes(path: Path) -> None:
    path.write_bytes(path.read_bytes())


def _link_elsewhere(path: Path) -> None:
    os.link(path, path.with_name("another-env-link"))


def _restore_mtime(path: Path) -> None:
    entry = os.stat(path)
    os.utime(path, ns=(entry.st_atime_ns, entry.st_mtime_ns))  # same mtime, new ctime


def test_plugin_does_not_dispatch_runnable_pointer_without_files(monkeypatch):
    calls = []
    pointer = _pointer([])
    pointer["_pointer_path"] = (
        "/prefix/share/conda-model/example-model/conda-model.json"
    )
    monkeypatch.setattr(
        subcommand, "_load_pointers", lambda prefix: {"example-model": pointer}
    )
    monkeypatch.setattr(subcommand, "_ensure_weights", lambda ptr: "")
    monkeypatch.setattr(
        subcommand,
        "_run_handler_for",
        lambda ptr, prefix: lambda *args: calls.append(args) or 0,
    )

    assert subcommand._cmd_run("/prefix", "example-model", text="hello") == 1
    assert not calls


def test_plugin_reports_partial_model_as_incomplete(tmp_path):
    first_payload = b"first"
    files = [_file("first.gguf", first_payload), _file("second.gguf", b"second")]
    pointer = _pointer(files)
    _prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    (model_dir / "first.gguf").write_bytes(first_payload)
    pointer["_pointer_path"] = str(pointer_path)

    assert subcommand._weights_status(pointer) == "incomplete"


def test_pending_downloads_repairs_corrupt_cache(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    extracted = tmp_path / "package"
    payload_dir = extracted / "share" / "conda-model" / pointer["model_id"]
    payload_dir.mkdir(parents=True)
    (payload_dir / "conda-model.json").write_text(json.dumps(pointer), encoding="utf-8")
    monkeypatch.setattr(
        announce.PackageCacheData,
        "get_entry_to_link",
        lambda _prec: SimpleNamespace(extracted_package_dir=str(extracted)),
    )
    root = str(tmp_path / "root")
    paths.prepare_cache_dir(root)
    cached = Path(paths.cached_path(file["source_sha256"], root, file["filename"]))
    cached.write_bytes(b"badbytes")

    assert len(announce.pending_downloads([object()], root)) == 1
    cached.write_bytes(payload)
    assert announce.pending_downloads([object()], root) == []


@pytest.mark.parametrize(
    ("state", "pending"),
    [
        ("missing", True),
        ("valid", False),
        ("corrupt-same-size", False),
        ("wrong-size", True),
        ("directory", True),
        ("symlink", True),
    ],
)
def test_pending_downloads_size_only_never_hashes(
    tmp_path, monkeypatch, state, pending
):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    monkeypatch.setattr(announce, "_metadata_for", lambda _prec: pointer)
    root = str(tmp_path / "root")
    paths.prepare_cache_dir(root)
    cached = Path(paths.cached_path(file["source_sha256"], root, file["filename"]))
    if state == "valid":
        cached.write_bytes(payload)
    elif state == "corrupt-same-size":
        cached.write_bytes(b"badbytes")
    elif state == "wrong-size":
        cached.write_bytes(b"bad")
    elif state == "directory":
        cached.mkdir()
    elif state == "symlink":
        outside = tmp_path / "outside"
        outside.write_bytes(payload)
        cached.symlink_to(outside)
    monkeypatch.setattr(
        plugin_fetch,
        "file_matches",
        lambda *args, **kwargs: pytest.fail("an install notice must not hash weights"),
    )

    assert bool(announce.pending_downloads([object()], root, verify=False)) is pending


@pytest.mark.parametrize("cached_present", [False, True])
def test_default_install_notice_never_hashes_or_downloads(
    tmp_path, monkeypatch, capsys, cached_present
):
    from conda_model import prefetch

    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    extracted = tmp_path / "package"
    payload_dir = extracted / "share" / "conda-model" / pointer["model_id"]
    payload_dir.mkdir(parents=True)
    (payload_dir / "conda-model.json").write_text(json.dumps(pointer), encoding="utf-8")
    monkeypatch.setattr(
        announce.PackageCacheData,
        "get_entry_to_link",
        lambda _prec: SimpleNamespace(extracted_package_dir=str(extracted)),
    )
    root = str(tmp_path / "root")
    if cached_present:
        paths.prepare_cache_dir(root)
        Path(
            paths.cached_path(file["source_sha256"], root, file["filename"])
        ).write_bytes(b"badbytes")
    monkeypatch.delenv("CONDA_MODEL_PREFETCH", raising=False)
    monkeypatch.setattr(
        prefetch, "context", SimpleNamespace(offline=False, quiet=False)
    )
    monkeypatch.setattr(
        fetch,
        "file_matches",
        lambda *args, **kwargs: pytest.fail("an install notice must not hash weights"),
    )
    monkeypatch.setattr(
        plugin_fetch,
        "file_matches",
        lambda *args, **kwargs: pytest.fail("an install notice must not hash weights"),
    )
    monkeypatch.setattr(
        plugin_fetch,
        "download_to_cache",
        lambda *args, **kwargs: pytest.fail(
            "a default install must not download weights"
        ),
    )
    action = PrefetchWeightsAction(target_prefix=root, link_precs=[object()])

    action.execute()

    output = capsys.readouterr()
    assert output.out == ""
    if cached_present:
        assert output.err == ""
    else:
        assert "example-model weights" in output.err
        assert "will download on first use" in output.err
        assert not Path(paths.cache_dir(root)).exists()


def test_optional_prefetch_uses_transaction_target_prefix(monkeypatch):
    from conda_model import prefetch

    monkeypatch.setenv("CONDA_MODEL_PREFETCH", "1")
    monkeypatch.setattr(
        prefetch, "context", SimpleNamespace(offline=False, quiet=False)
    )
    seen = []
    target = "/custom/envs/model"
    descriptor = {
        "model_id": "example-model",
        "filename": "model.gguf",
        "source_url": "https://example.invalid/model.gguf",
        "source_sha256": "a" * 64,
        "size_bytes": 8,
    }
    monkeypatch.setattr(
        announce,
        "pending_downloads",
        lambda link_precs, root, *, verify: (
            seen.append((link_precs, root, verify)) or [descriptor]
        ),
    )
    monkeypatch.setattr(
        plugin_fetch,
        "download_to_cache",
        lambda *args, **kwargs: seen.append((args, kwargs)) or "/cache/model.gguf",
    )
    action = PrefetchWeightsAction(target_prefix=target, link_precs=[object()])

    action.execute()

    assert seen[0][1] == target
    assert seen[0][2] is True
    assert seen[1][1]["root"] == target


def test_plugin_gc_runs_full_cleanup_for_target_prefix(monkeypatch):
    seen = []
    monkeypatch.setattr(gc, "sweep", lambda prefix: seen.append(prefix) or ["blob"])

    assert plugin_gc.sweep("/target") == ["blob"]
    assert seen == ["/target"]
