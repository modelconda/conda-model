from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from conda_model_core import cli, dispatch, engine_descriptor, ensure, llama_server

from conda_model import subcommand

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _entry(**overrides) -> dict:
    entry = {
        "binary": "test-server",
        "args": ["--model", "${WEIGHTS}", "--host", "${HOST}", "--port", "${PORT}"],
        "protocol": "openai",
        "endpoint": "/v1",
        "auth": {"flag": "--api-key"},
    }
    entry.update(overrides)
    return entry


def _descriptor(**overrides) -> dict:
    descriptor = {
        "schema_version": 1,
        "engine": "test-engine",
        "runtime": "Test runtime (CPU)",
        "serve": {"text-generation": _entry()},
    }
    descriptor.update(overrides)
    return descriptor


def _pointer(engine: str = "test-engine", **overrides) -> dict:
    pointer = {
        "schema_version": 2,
        "model_id": "tiny-model",
        "format": "gguf",
        "quant": "q4km",
        "engine": engine,
        "task": "text-generation",
        "license": "Apache-2.0",
        "source_revision": "a" * 40,
        "weights_subpath": "model.gguf",
        "files": [
            {
                "filename": "model.gguf",
                "source_url": "https://example.invalid/model.gguf",
                "source_sha256": "b" * 64,
                "size_bytes": 1,
            }
        ],
    }
    pointer.update(overrides)
    return pointer


def _install(prefix: Path, descriptor: dict) -> Path:
    path = (
        prefix
        / "share"
        / "conda-model"
        / "engines"
        / descriptor["engine"]
        / engine_descriptor.DESCRIPTOR_FILENAME
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(descriptor), encoding="utf-8")
    return path


def _binary(
    prefix: Path, name: str = "test-server", directory: str = "bin", suffix: str = ""
) -> Path:
    path = prefix / directory / f"{name}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    return path


def _recipe(engine: str) -> dict:
    return json.loads(
        (FIXTURES / engine / engine_descriptor.DESCRIPTOR_FILENAME).read_text(
            encoding="utf-8"
        )
    )


@pytest.fixture
def recorder(monkeypatch):
    calls = []

    def record(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 7)

    monkeypatch.setattr(dispatch.subprocess, "run", record)
    return calls


INVALID_DESCRIPTORS = [
    None,
    [],
    {},
    _descriptor(schema_version=True),
    _descriptor(schema_version=2),
    _descriptor(schema_version="1"),
    _descriptor(engine="../test"),
    _descriptor(engine="CON"),
    _descriptor(engine="name."),
    _descriptor(engine="bad\x00name"),
    _descriptor(engine=""),
    _descriptor(runtime=""),
    _descriptor(runtime="  "),
    _descriptor(runtime=1),
    _descriptor(runtime="bad\x00name"),
    _descriptor(serve=[]),
    _descriptor(serve={"": _entry()}),
    _descriptor(serve={"text-generation": []}),
]
for field, values in {
    "binary": [
        None,
        "",
        ".",
        "..",
        "CON",
        "server:",
        "server.",
        "bad\nname",
        "../server",
        "/bin/server",
        "server\\run",
        "${UNKNOWN}",
        "${HOST}",
        "server-${PORT}",
    ],
    "args": [None, "--model", [1], ["bad\x00arg"], ["${UNKNOWN}"], ["${HOST"]],
    "protocol": [None, "", " ", "openai\x00"],
    "endpoint": [None, "", "v1", "/v1\x00"],
    "extra_args": [None, 1, "true"],
    "auth": [
        None,
        [],
        {},
        {"flag": "--key", "env": "KEY"},
        {"flag": ""},
        {"flag": 1},
        {"env": ""},
        {"env": "1KEY"},
        {"env": "BAD=KEY"},
    ],
}.items():
    for value in values:
        INVALID_DESCRIPTORS.append(
            _descriptor(serve={"text-generation": _entry(**{field: value})})
        )
for field in ("binary", "args", "protocol", "endpoint"):
    descriptor = _descriptor()
    del descriptor["serve"]["text-generation"][field]
    INVALID_DESCRIPTORS.append(descriptor)


@pytest.mark.parametrize("frontend", [cli, subcommand], ids=["cm", "plugin"])
@pytest.mark.parametrize("verb", ["run", "chat"])
def test_onnx_frontends_report_no_path_before_materialization(
    tmp_path, monkeypatch, capsys, frontend, verb
):
    _install(tmp_path, _recipe("onnx-engine"))
    pointer = _pointer(
        "onnx-engine", format="onnx", quant="int4", files=[], weights_subpath=""
    )
    path = tmp_path / "share" / "conda-model" / pointer["model_id"] / "conda-model.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(pointer), encoding="utf-8")
    monkeypatch.setattr(cli, "_ensure_present", lambda *a: pytest.fail("materialized"))
    monkeypatch.setattr(
        subcommand, "_ensure_weights", lambda *a: pytest.fail("materialized")
    )
    if verb == "chat":
        status = frontend._cmd_chat(str(tmp_path), pointer["model_id"], [])
    elif frontend is cli:
        status = frontend._cmd_run(str(tmp_path), pointer["model_id"], "hello", [])
    else:
        status = frontend._cmd_run(str(tmp_path), pointer["model_id"], text="hello")
    error = capsys.readouterr().err
    assert status == (2 if verb == "chat" else 1)
    assert ("no interactive REPL" if verb == "chat" else "onnx-engine") in error
    assert "Upgrade" not in error
    assert "Traceback" not in error


@pytest.mark.parametrize("frontend", [cli, subcommand], ids=["cm", "plugin"])
def test_missing_engine_descriptor_is_not_solve_only(
    tmp_path, monkeypatch, capsys, frontend
):
    pointer = _pointer(
        "onnx-engine", format="onnx", quant="int4", files=[], weights_subpath=""
    )
    path = tmp_path / "share" / "conda-model" / pointer["model_id"] / "conda-model.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(pointer), encoding="utf-8")
    monkeypatch.setattr(cli, "_ensure_present", lambda *a: pytest.fail("materialized"))
    monkeypatch.setattr(
        subcommand, "_ensure_weights", lambda *a: pytest.fail("materialized")
    )
    status = (
        frontend._cmd_run(str(tmp_path), pointer["model_id"], "hello", [])
        if frontend is cli
        else frontend._cmd_run(str(tmp_path), pointer["model_id"], text="hello")
    )
    assert status == 1
    error = capsys.readouterr().err
    assert "descriptor not found" in error
    assert "Reinstall onnx-engine" in error
    assert "solve/gate-only" not in error


@pytest.mark.parametrize("frontend", [cli, subcommand], ids=["cm", "plugin"])
@pytest.mark.parametrize(
    "case", ["valid", "missing", "missing-decision", "bad-command", "no-serve"]
)
def test_decision_chat_advertises_only_compatible_serve_paths(
    tmp_path, capsys, frontend, case
):
    descriptor = _recipe("laya-engine")
    if case == "valid":
        descriptor["serve"]["decision"]["endpoint"] = "/custom/decision"
    elif case == "missing":
        descriptor.pop("run")
    elif case == "missing-decision":
        descriptor["run"] = {}
    elif case == "bad-command":
        descriptor["serve"]["decision"]["args"][2] = "other_adapter"
    elif case == "no-serve":
        descriptor["serve"] = {}
    _install(tmp_path, descriptor)
    pointer = _pointer("laya-engine", task="decision")
    path = tmp_path / "share" / "conda-model" / pointer["model_id"] / "conda-model.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(pointer), encoding="utf-8")
    assert frontend._cmd_chat(str(tmp_path), pointer["model_id"], []) == 2
    error = capsys.readouterr().err
    verb = "cm" if frontend is cli else "conda model"
    assert f"{verb} decide {pointer['model_id']}" in error
    assert ("endpoint:" in error) is (case == "valid")
    assert ("POST /custom/decision" in error) is (case == "valid")
    assert "Traceback" not in error


@pytest.mark.parametrize("frontend", [cli, subcommand], ids=["cli", "plugin"])
@pytest.mark.parametrize("engine", ["mlx-engine", "test-engine"])
@pytest.mark.parametrize("api_key", ["secret", ""])
def test_frontend_auth_refusal_precedes_materialization(
    tmp_path, monkeypatch, capsys, frontend, engine, api_key
):
    descriptor = _recipe(engine) if engine == "mlx-engine" else _descriptor()
    descriptor["serve"]["text-generation"].pop("auth", None)
    _install(tmp_path, descriptor)
    pointer = _pointer(engine)
    pointer_path = (
        tmp_path / "share" / "conda-model" / pointer["model_id"] / "conda-model.json"
    )
    pointer_path.parent.mkdir(parents=True)
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
    forbidden_calls = []

    def forbidden(*args, **kwargs):
        forbidden_calls.append((args, kwargs))
        raise AssertionError("auth must be refused before materialization or launch")

    monkeypatch.setattr(cli, "_ensure_present", forbidden)
    monkeypatch.setattr(subcommand, "_ensure_weights", forbidden)
    monkeypatch.setattr(ensure, "ensure_weights", forbidden)
    monkeypatch.setattr(dispatch, "serve_model", forbidden)
    monkeypatch.setattr(dispatch.subprocess, "run", forbidden)
    monkeypatch.setattr(dispatch, "MSG_PREFIX", dispatch.MSG_PREFIX)
    assert (
        frontend._cmd_serve(
            str(tmp_path), pointer["model_id"], "localhost", "8000", api_key, []
        )
        == 1
    )
    message = f"--api-key is not supported by {engine} (the engine descriptor declares no auth)."
    prefix = "cm serve" if frontend is cli else "conda model serve"
    captured = capsys.readouterr()
    assert captured.err == f"{prefix}: {message}\n"
    assert captured.out == ""
    assert forbidden_calls == []
    assert not (pointer_path.parent / "model.gguf").exists()


@pytest.mark.parametrize("frontend", [cli, subcommand], ids=["cm", "conda-model"])
@pytest.mark.parametrize(
    "engine,case",
    [
        ("llamacpp-engine", "missing-run"),
        ("llamacpp-engine", "missing-decision"),
        ("laya-engine", "missing-run"),
        ("laya-engine", "missing-decision"),
        ("laya-engine", "bad-command"),
    ],
)
def test_incompatible_decision_serve_fails_before_materializing(
    tmp_path, monkeypatch, capsys, recorder, frontend, engine, case
):
    descriptor = _recipe(engine)
    if case == "missing-run":
        descriptor.pop("run")
    elif case == "missing-decision":
        descriptor["run"] = {}
    else:
        descriptor["serve"]["decision"]["args"][2] = "other_adapter"
    _install(tmp_path, descriptor)
    pointer = _pointer(engine, task="decision")
    pointer_path = (
        tmp_path / "share" / "conda-model" / pointer["model_id"] / "conda-model.json"
    )
    pointer_path.parent.mkdir(parents=True)
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
    monkeypatch.setattr(
        cli, "_ensure_present", lambda *args: pytest.fail("materialized")
    )
    monkeypatch.setattr(
        subcommand, "_ensure_weights", lambda *args: pytest.fail("materialized")
    )
    status = frontend._cmd_serve(
        str(tmp_path), pointer["model_id"], "localhost", "8000", None, []
    )
    assert status == 1
    error = capsys.readouterr().err
    if case == "bad-command":
        assert "incompatible with its Python adapter" in error
        assert f"Reinstall or upgrade {engine}" in error
    else:
        assert "lacks decision run metadata" in error
        assert f"Upgrade {engine}" in error
    assert recorder == []


@pytest.mark.parametrize("frontend", [cli, subcommand], ids=["cm", "plugin"])
@pytest.mark.parametrize(
    "engine,task,verb",
    [
        ("llamacpp-engine", "text-generation", "run"),
        ("llamacpp-engine", "text-generation", "chat"),
        ("llamacpp-engine", "image-text-to-text", "run"),
        ("whispercpp-engine", "speech-to-text", "run"),
        ("diffusers-engine", "text-to-image", "run"),
        ("laya-engine", "decision", "run"),
    ],
)
def test_legacy_frontends_report_missing_dispatch_metadata(
    tmp_path, monkeypatch, capsys, frontend, engine, task, verb
):
    descriptor = _recipe(engine)
    descriptor.pop("run", None)
    descriptor.pop("chat", None)
    descriptor.pop("module", None)
    _install(tmp_path, descriptor)
    pointer = _pointer(engine, task=task)
    path = tmp_path / "share" / "conda-model" / pointer["model_id"] / "conda-model.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(pointer), encoding="utf-8")
    monkeypatch.setattr(
        cli, "_ensure_present", lambda *args: pytest.fail("materialized")
    )
    monkeypatch.setattr(
        subcommand, "_ensure_weights", lambda *args: pytest.fail("materialized")
    )
    if verb == "chat":
        status = frontend._cmd_chat(str(tmp_path), pointer["model_id"], [])
    else:
        status = (
            frontend._cmd_run(str(tmp_path), pointer["model_id"], "hello", [])
            if frontend is cli
            else frontend._cmd_run(str(tmp_path), pointer["model_id"], text="hello")
        )
    assert status == 1
    error = capsys.readouterr().err
    assert f"Upgrade {engine}" in error
    assert "Traceback" not in error


MATRIX = [
    ("llamacpp-engine", "text-generation", "llama-cli", "llama-cli", True),
    ("mlx-engine", "text-generation", "mlx-generate", "mlx-chat", True),
    ("vllm-engine", "text-generation", "vllm-generate", None, True),
    ("airllm-engine", "text-generation", "python", None, False),
    ("llamacpp-engine", "decision", "systemone-server", None, True),
    ("laya-engine", "decision", "python", None, True),
    ("whispercpp-engine", "speech-to-text", "whisper-cli", None, False),
    ("llamacpp-engine", "image-text-to-text", "llama-mtmd", None, False),
    ("diffusers-engine", "text-to-image", "python", None, False),
    ("llamacpp-engine", "embedding", None, None, False),
    ("onnx-engine", "text-generation", None, None, False),
]


@pytest.mark.parametrize("frontend", [cli, subcommand], ids=["cm", "plugin"])
@pytest.mark.parametrize("engine,task,run_mode,chat_mode,serves", MATRIX)
@pytest.mark.parametrize("generation", ["current", "legacy"])
@pytest.mark.parametrize("verb", ["run", "chat", "serve", "decide"])
def test_frontend_skew_matrix(
    tmp_path,
    monkeypatch,
    capsys,
    frontend,
    engine,
    task,
    run_mode,
    chat_mode,
    serves,
    generation,
    verb,
):
    descriptor = _recipe(engine)
    if generation == "legacy":
        for field in ("run", "chat", "module"):
            descriptor.pop(field, None)
    _install(tmp_path, descriptor)
    pointer = _pointer(engine, task=task)
    path = tmp_path / "share" / "conda-model" / pointer["model_id"] / "conda-model.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(pointer), encoding="utf-8")
    calls = []
    monkeypatch.setattr(cli, "_ensure_present", lambda *a, **k: "/weights")
    monkeypatch.setattr(subcommand, "_ensure_weights", lambda *a, **k: "/weights")
    for mode in dispatch._RUN_MODES:
        monkeypatch.setitem(
            dispatch._RUN_MODES, mode, lambda *a, **k: calls.append("run") or 0
        )
    for mode in dispatch._CHAT_MODES:
        monkeypatch.setitem(
            dispatch._CHAT_MODES, mode, lambda *a, **k: calls.append("chat") or 0
        )
    monkeypatch.setattr(
        dispatch, "_run_python_adapter", lambda *a, **k: calls.append("run") or 0
    )
    monkeypatch.setattr(
        llama_server, "check_decision_engine_args", lambda *a, **k: None
    )
    entry = descriptor["serve"].get(task)
    if entry:
        _binary(
            tmp_path, "python" if entry["binary"] == "${PYTHON}" else entry["binary"]
        )
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda *a, **k: calls.append("serve") or subprocess.CompletedProcess(a[0], 0),
    )
    args = SimpleNamespace(
        choice=["q=a,b"],
        score=[],
        noul=[],
        ask=[],
        questions_file=None,
        decision_json=False,
    )
    if verb == "serve":
        status = frontend._cmd_serve(
            str(tmp_path), pointer["model_id"], "localhost", "8000", None, []
        )
    elif verb == "chat":
        status = frontend._cmd_chat(str(tmp_path), pointer["model_id"], [])
    elif verb == "decide" or (verb == "run" and task == "decision" and frontend is cli):
        status = (
            frontend._cmd_decide(
                str(tmp_path), pointer["model_id"], ["state", "--choice", "q=a,b"], []
            )
            if frontend is cli
            else frontend._cmd_decide(
                str(tmp_path), pointer["model_id"], args, "state", []
            )
        )
    elif frontend is cli:
        status = frontend._cmd_run(str(tmp_path), pointer["model_id"], "hello", [])
    else:
        status = frontend._cmd_run(
            str(tmp_path),
            pointer["model_id"],
            text="hello",
            image="image",
            audio="audio",
            args=args,
        )
    error = capsys.readouterr().err
    assert "Traceback" not in error
    if verb == "serve":
        expected = serves and not (generation == "legacy" and task == "decision")
        if serves and not expected:
            assert "Upgrade" in error
    elif verb == "chat":
        expected = (
            generation == "current"
            and task == "text-generation"
            and chat_mode is not None
        )
        if (
            generation == "legacy" and task == "text-generation"
        ) or engine == "onnx-engine":
            assert ("Upgrade" in error) is (generation == "legacy")
    elif verb == "decide" and task != "decision":
        expected = False
    else:
        expected = generation == "current" and run_mode is not None
        if frontend is cli and task in {"speech-to-text", "image-text-to-text"}:
            expected = False
        if generation == "legacy":
            assert "Upgrade" in error
    assert (status == 0) is expected
    assert bool(calls) is expected


@pytest.mark.parametrize("frontend", [cli, subcommand], ids=["cm", "plugin"])
def test_new_vocabulary_requires_frontend_runtime_upgrade(
    tmp_path, monkeypatch, capsys, frontend
):
    descriptor = _recipe("llamacpp-engine")
    descriptor["run"]["text-generation"] = "future-native-mode"
    _install(tmp_path, descriptor)
    pointer = _pointer("llamacpp-engine")
    path = tmp_path / "share" / "conda-model" / pointer["model_id"] / "conda-model.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(pointer), encoding="utf-8")
    monkeypatch.setattr(cli, "_ensure_present", lambda *a: pytest.fail("materialized"))
    monkeypatch.setattr(
        subcommand, "_ensure_weights", lambda *a: pytest.fail("materialized")
    )
    status = (
        frontend._cmd_run(str(tmp_path), pointer["model_id"], "hello", [])
        if frontend is cli
        else frontend._cmd_run(str(tmp_path), pointer["model_id"], text="hello")
    )
    assert status == 1
    error = capsys.readouterr().err
    assert "Upgrade conda-model-core in the frontend" in error
    assert "Traceback" not in error
