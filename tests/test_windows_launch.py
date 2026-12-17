import json
import os
from types import SimpleNamespace

import pytest
from conda_model_core import cli, dispatch

from conda_model import subcommand
from tests.helpers import pointer as make_pointer


def _file(prefix, directory, name):
    path = prefix / directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def _windows(monkeypatch):
    monkeypatch.setattr(
        dispatch, "os", SimpleNamespace(name="nt", path=os.path, environ=os.environ)
    )


def _descriptor(binary="runner"):
    return {
        "schema_version": 1,
        "engine": "test-engine",
        "runtime": "test-runtime",
        "serve": {
            "text-generation": {
                "binary": binary,
                "args": [
                    "--model",
                    "${WEIGHTS}",
                    "--host",
                    "${HOST}",
                    "--port",
                    "${PORT}",
                ],
                "protocol": "openai",
                "endpoint": "/v1",
                "auth": {"flag": "--api-key"},
            }
        },
    }


def _install(prefix, descriptor):
    path = (
        prefix
        / "share"
        / "conda-model"
        / "engines"
        / "test-engine"
        / "conda-model-engine.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(descriptor), encoding="utf-8")


def _pointer():
    return make_pointer(
        model_id="test-model",
        engine="test-engine",
        engine_args=["--label", "x & injected"],
    )


def _no_launch(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a Windows batch wrapper must not be launched")

    monkeypatch.setattr(dispatch.subprocess, "run", forbidden)
    monkeypatch.setattr(dispatch.subprocess, "Popen", forbidden)


@pytest.mark.parametrize("frontend", [cli, subcommand], ids=["cm", "plugin"])
@pytest.mark.parametrize("verb", ["run", "chat", "serve"])
def test_frontends_refuse_wrappers(tmp_path, monkeypatch, capsys, frontend, verb):
    descriptor = _descriptor("llama-server")
    descriptor.update(
        run={"text-generation": "llama-cli"}, chat={"text-generation": "llama-cli"}
    )
    _install(tmp_path, descriptor)
    pointer = _pointer()
    monkeypatch.setattr(cli, "_load_pointer", lambda *args: ("pointer.json", pointer))
    monkeypatch.setattr(
        subcommand, "_load_pointers", lambda *args: {"test-model": pointer}
    )
    monkeypatch.setattr(cli, "_ensure_present", lambda *args: "weights.gguf")
    monkeypatch.setattr(subcommand, "_ensure_weights", lambda *args: "weights.gguf")
    _file(
        tmp_path, "Scripts", "llama-server.cmd" if verb == "serve" else "llama-run.cmd"
    )
    _windows(monkeypatch)
    _no_launch(monkeypatch)
    if verb == "run":
        status = (
            frontend._cmd_run(str(tmp_path), "test-model", "prompt & injected", [])
            if frontend is cli
            else frontend._cmd_run(
                str(tmp_path), "test-model", text="prompt & injected"
            )
        )
    elif verb == "chat":
        status = frontend._cmd_chat(str(tmp_path), "test-model", ["x & injected"])
    else:
        status = frontend._cmd_serve(
            str(tmp_path), "test-model", "localhost", "8000", None, ["x & injected"]
        )
    assert status == 1
    error = capsys.readouterr().err
    assert "batch wrapper" in error
    assert "Traceback" not in error
