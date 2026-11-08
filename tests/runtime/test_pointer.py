import json
import os
import runpy
from copy import deepcopy
from errno import EXDEV
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from conda_model_plugin import announce, subcommand
from conda_model_runtime import cli, ensure

REVISION = "1" * 40
DIGEST = "2" * 64


def _file(filename="model.gguf"):
    return {
        "filename": filename,
        "source_url": f"https://example.invalid/{REVISION}/{filename}",
        "source_sha256": DIGEST,
        "size_bytes": 4_683_074_240,
    }


def _pointer(files=None, weights_subpath=None):
    files = [_file()] if files is None else files
    if weights_subpath is None:
        weights_subpath = files[0]["filename"] if len(files) == 1 else ""
    return {
        "schema_version": 2,
        "model_id": "example-model",
        "format": "gguf",
        "quant": "q4_k_m",
        "engine": "llamacpp-engine",
        "task": "text-generation",
        "license": "Apache-2.0",
        "source_revision": REVISION if files else "main",
        "weights_subpath": weights_subpath,
        "files": files,
    }


def _write_pointer(path, pointer):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pointer), encoding="utf-8")


def test_validate_pointer_accepts_current_single_multi_and_solve_only_v2():
    single = _pointer()
    multi = _pointer([_file("model.gguf"), _file("projector.gguf")])
    solve_only = _pointer([])

    assert ensure.validate_pointer(single) is single
    assert ensure.validate_pointer(multi) is multi
    assert ensure.validate_pointer(solve_only) is solve_only


@pytest.mark.parametrize("value", [None, [], "pointer"])
def test_validate_pointer_rejects_non_object(value):
    with pytest.raises(ensure.PointerValidationError, match="JSON object"):
        ensure.validate_pointer(value)


@pytest.mark.parametrize("version", [True, "2", 1, 3])
def test_validate_pointer_rejects_unknown_or_non_integer_schema(version):
    pointer = _pointer()
    pointer["schema_version"] = version

    with pytest.raises(ensure.PointerValidationError, match="schema_version"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize("files", [None, {}, "files", [_file(), "not-an-object"]])
def test_validate_pointer_rejects_bad_files_shape(files):
    pointer = _pointer()
    pointer["files"] = files

    with pytest.raises(ensure.PointerValidationError, match="files"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize(
    "filename",
    [
        "../x",
        "/x",
        r"C:\x",
        "D:escape",
        "a/b",
        r"a\b",
        ".",
        "..",
        "NUL",
        "COM1.txt",
        "trailing.",
        "trailing ",
        "bad\0name",
    ],
)
def test_validate_pointer_rejects_unsafe_filename(filename):
    pointer = _pointer([_file(filename)], weights_subpath=filename)

    with pytest.raises(ensure.PointerValidationError, match="relative path component"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_rejects_lone_unicode_surrogate():
    pointer = _pointer([_file("\udcff")], weights_subpath="\udcff")

    with pytest.raises(ensure.PointerValidationError, match="valid UTF-8"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_rejects_duplicate_filenames():
    pointer = _pointer([_file(), _file()])

    with pytest.raises(ensure.PointerValidationError, match="duplicate filename"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_rejects_pointer_filename_as_weight():
    pointer = _pointer([_file("conda-model.json")], weights_subpath="conda-model.json")

    with pytest.raises(ensure.PointerValidationError, match="reserved for the pointer"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_rejects_runtime_receipt_prefix():
    filename = f"{ensure.OWNERSHIP_RECEIPT_PREFIX}user.json"
    pointer = _pointer([_file(filename)], weights_subpath=filename)

    with pytest.raises(ensure.PointerValidationError, match="ownership prefix"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_rejects_case_insensitive_filename_collision():
    pointer = _pointer([_file("Model.gguf"), _file("model.gguf")])

    with pytest.raises(ensure.PointerValidationError, match="duplicate filename"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize("weights_subpath", ["missing.gguf", "../model.gguf", 1])
def test_validate_pointer_rejects_invalid_weights_subpath(weights_subpath):
    pointer = _pointer(weights_subpath=weights_subpath)

    with pytest.raises(ensure.PointerValidationError, match="weights_subpath"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize(
    "url", ["http://example.invalid/model", "file:///tmp/model", "https:"]
)
def test_validate_pointer_rejects_non_https_source_url(url):
    pointer = _pointer()
    pointer["files"][0]["source_url"] = url

    with pytest.raises(ensure.PointerValidationError, match="HTTPS URL"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize("digest", [None, "", "A" * 64, "a" * 63, 1])
def test_validate_pointer_rejects_invalid_digest(digest):
    pointer = _pointer()
    pointer["files"][0]["source_sha256"] = digest

    with pytest.raises(ensure.PointerValidationError, match="SHA-256"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_requires_digest_field():
    pointer = _pointer()
    del pointer["files"][0]["source_sha256"]

    with pytest.raises(ensure.PointerValidationError, match="source_sha256"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize("size", [None, True, "42", 0, -1])
def test_validate_pointer_rejects_invalid_size(size):
    pointer = _pointer()
    pointer["files"][0]["size_bytes"] = size

    with pytest.raises(ensure.PointerValidationError, match="positive integer"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_requires_immutable_revision_for_remote_files():
    pointer = _pointer()
    pointer["source_revision"] = "main"

    with pytest.raises(ensure.PointerValidationError, match="40-character commit"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize(
    "model", ["../escape", "/escape", r"C:\escape", "D:escape", "a/b", r"a\b"]
)
def test_runtime_model_name_cannot_escape_installed_root(tmp_path, capsys, model):
    assert cli._load_pointer(str(tmp_path), model) is None
    assert "invalid model name" in capsys.readouterr().err


def test_resolver_never_returns_outside_pointer_directory(tmp_path):
    pointer = _pointer()
    resolved = ensure.resolved_weights_path(pointer, str(tmp_path))

    assert os.path.commonpath((str(tmp_path), resolved)) == str(tmp_path)

    escaped = deepcopy(pointer)
    escaped["files"][0]["filename"] = "../escape"
    escaped["weights_subpath"] = "../escape"
    with pytest.raises(ensure.PointerValidationError):
        ensure.resolved_weights_path(escaped, str(tmp_path))


def test_ensure_rejects_pointer_outside_target_prefix(tmp_path):
    other_prefix = tmp_path / "other"
    pointer_path = (
        other_prefix / "share" / "conda-model" / "example-model" / "conda-model.json"
    )
    _write_pointer(pointer_path, _pointer([]))

    with pytest.raises(ensure.PointerValidationError, match="directly beneath"):
        ensure.ensure_weights(str(pointer_path), str(tmp_path / "target"))


def test_ensure_rejects_symlinked_model_directory(tmp_path):
    prefix = tmp_path / "prefix"
    model_root = prefix / "share" / "conda-model"
    outside = tmp_path / "outside" / "example-model"
    pointer_path = outside / "conda-model.json"
    _write_pointer(pointer_path, _pointer([]))
    model_root.mkdir(parents=True)
    (model_root / "example-model").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ensure.PointerValidationError, match="symlinked components"):
        ensure.ensure_weights(
            str(model_root / "example-model" / "conda-model.json"), str(prefix)
        )


def test_load_pointer_rejects_symlink(tmp_path):
    target = tmp_path / "target.json"
    _write_pointer(target, _pointer([]))
    link = tmp_path / "conda-model.json"
    link.symlink_to(target)

    with pytest.raises(ensure.PointerValidationError, match="must not be a symlink"):
        ensure.load_pointer(str(link))


def test_load_pointer_rejects_invalid_utf8(tmp_path):
    pointer = tmp_path / "conda-model.json"
    pointer.write_bytes(b"\xff")

    with pytest.raises(ensure.PointerValidationError, match="valid UTF-8"):
        ensure.load_pointer(str(pointer))


def test_ensure_does_not_follow_destination_symlink(tmp_path):
    prefix = tmp_path / "prefix"
    model_dir = prefix / "share" / "conda-model" / "example-model"
    pointer_path = model_dir / "conda-model.json"
    _write_pointer(pointer_path, _pointer())
    outside = tmp_path / "outside.gguf"
    (model_dir / "model.gguf").symlink_to(outside)

    with pytest.raises(ensure.ModelMaterializationError, match="symlink destination"):
        ensure.ensure_weights(str(pointer_path), str(prefix))
    assert not outside.exists()


def test_cross_filesystem_copy_does_not_follow_predictable_temp_symlink(
    tmp_path, monkeypatch
):
    prefix = tmp_path / "prefix"
    model_dir = prefix / "share" / "conda-model" / "example-model"
    pointer_path = model_dir / "conda-model.json"
    _write_pointer(pointer_path, _pointer())

    cached = tmp_path / "cached.gguf"
    cached.write_bytes(b"SAFE")
    pointer = _pointer()
    pointer["files"][0]["source_sha256"] = sha256(b"SAFE").hexdigest()
    pointer["files"][0]["size_bytes"] = 4
    _write_pointer(pointer_path, pointer)
    outside = tmp_path / "outside.gguf"
    predictable = model_dir / f"model.gguf.partial.{os.getpid()}"
    predictable.symlink_to(outside)
    monkeypatch.setattr(ensure, "download_to_cache", lambda *args: str(cached))

    def cross_filesystem(*args):
        raise OSError(EXDEV, "cross-device link")

    monkeypatch.setattr(ensure.os, "link", cross_filesystem)

    result = ensure.ensure_weights(str(pointer_path), str(prefix))

    assert result == str(model_dir / "model.gguf")
    assert (model_dir / "model.gguf").read_bytes() == b"SAFE"
    assert predictable.is_symlink()
    assert not outside.exists()


def test_plugin_loaders_reject_the_same_invalid_pointer(tmp_path, monkeypatch):
    pointer = _pointer([])
    pointer["schema_version"] = 3

    installed = tmp_path / "prefix" / "share" / "conda-model" / "example-model"
    _write_pointer(installed / "conda-model.json", pointer)
    assert subcommand._load_pointers(str(tmp_path / "prefix")) == {}

    extracted = tmp_path / "package"
    _write_pointer(
        extracted / "share" / "conda-model" / "example-model" / "conda-model.json",
        pointer,
    )
    entry = SimpleNamespace(extracted_package_dir=str(extracted))
    monkeypatch.setattr(
        announce.PackageCacheData, "get_entry_to_link", lambda _prec: entry
    )
    assert announce._metadata_for(object()) is None


def test_demo_package_builder_uses_runtime_validation():
    build_channel = runpy.run_path(
        Path(__file__).parents[2] / "scripts" / "build_channel.py"
    )

    with pytest.raises(ensure.PointerValidationError, match="model_id"):
        build_channel["_pointer"](
            "../escape",
            fmt="gguf",
            quant="q4_k_m",
            engine="llamacpp-engine",
            task="text-generation",
            license_="Apache-2.0",
            rev=REVISION,
            files=[_file()],
            multi_file=False,
        )

    assert "rm -rf" not in build_channel["PRE_UNLINK"]
    assert "rmdir /S" not in build_channel["PRE_UNLINK_BAT"]
    assert "conda_model_runtime.gc" in build_channel["PRE_UNLINK"]
    assert "conda_model_runtime.gc" in build_channel["PRE_UNLINK_BAT"]


def test_demo_package_builder_places_native_pre_unlink_hooks():
    build_channel = runpy.run_path(
        Path(__file__).parents[2] / "scripts" / "build_channel.py"
    )
    model_files = build_channel["_model_extra_files"]

    linux = model_files("example-model-pkg", "example-model", b"{}", "linux-64")
    windows = model_files("example-model-pkg", "example-model", b"{}", "win-64")

    assert "bin/.example-model-pkg-pre-unlink.sh" in linux
    assert not any(path.endswith(".bat") for path in linux)
    assert "Scripts/.example-model-pkg-pre-unlink.bat" in windows
    assert not any(path.endswith(".sh") for path in windows)
