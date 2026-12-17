import json
from types import SimpleNamespace

from conda_model import announce, subcommand
from tests.helpers import pointer as _pointer


def _write_pointer(path, pointer):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pointer), encoding="utf-8")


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
