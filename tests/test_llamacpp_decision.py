"""Decisions on llama.cpp: the request/response contract additions, the GGUF header reader, the
temporary llama-server, and the front ends' typed error handling."""

from __future__ import annotations

import json
import os
import shutil
import stat
import struct
import sys
import time
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from conda_model_core import (
    cli,
    decision,
    dispatch,
    engine_descriptor,
    ensure,
    llama_server,
)
from conda_model_core.exceptions import (
    DecisionEngineArgsError,
    DecisionEngineError,
    DecisionRequestError,
    DecisionResponseError,
)

from conda_model import install, subcommand

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
LAYA_ARGS = ["--ctx-size", "4096", "--batch-size", "4096", "--ubatch-size", "4096"]

STATE = "Customer: I was charged twice for my order and nobody answers the phone."


def _request(**kwargs) -> dict:
    kwargs.setdefault("choices", ["department=billing,technical,shipping"])
    return decision.build_request(STATE, **kwargs)


def _server_response() -> dict:
    """A llama-server 0.6.0 response: `model`, per-answer `type`, `usage`, no noul confidence."""
    return {
        "model": "/cache/Laya-Q8_0.gguf",
        "answers": {
            "department": {
                "type": "choice",
                "choice": "billing",
                "probabilities": {
                    "billing": 0.9825,
                    "technical": 0.0044,
                    "shipping": 0.0131,
                },
                "confidence": 0.9737,
            },
            "angry": {"type": "noul", "noul": 0.8317},
            "urgency": {
                "type": "score",
                "score": 2.6316,
                "legend": {
                    "0": "can wait",
                    "1": "this week",
                    "2": "today",
                    "3": "right now",
                },
                "probabilities": {"0": 0.0138, "1": 0.0376, "2": 0.2517, "3": 0.6969},
                "confidence": 0.6316,
            },
        },
        "usage": {"input_tokens": 125, "output_tokens": 0},
    }


def _full_request() -> dict:
    return _request(
        scores=["urgency=can wait,this week,today,right now"],
        nouls=["angry=Is the customer angry?"],
    )


# --- decision contract additions ------------------------------------------------------------------


def _noul_request(criteria: dict) -> dict:
    return decision.validate_request(
        {
            "state": STATE,
            "questions": {
                "angry": {
                    "type": "noul",
                    "instructions": "Is the customer angry?",
                    "criteria": criteria,
                }
            },
        }
    )


# --- GGUF header ----------------------------------------------------------------------------------


def _gguf_string(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def _kv(key: str, value) -> bytes:
    if isinstance(value, str):
        return _gguf_string(key) + struct.pack("<I", 8) + _gguf_string(value)
    if isinstance(value, bool):
        return _gguf_string(key) + struct.pack("<I", 7) + struct.pack("<?", value)
    if isinstance(value, float):
        return _gguf_string(key) + struct.pack("<I", 6) + struct.pack("<f", value)
    if isinstance(value, list):  # array of strings
        items = b"".join(_gguf_string(item) for item in value)
        return (
            _gguf_string(key)
            + struct.pack("<I", 9)
            + struct.pack("<IQ", 8, len(value))
            + items
        )
    return _gguf_string(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _write_gguf(path: Path, pairs: list[tuple[str, object]]) -> Path:
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs))
    path.write_bytes(header + b"".join(_kv(key, value) for key, value in pairs))
    return path


def _laya_gguf(path: Path) -> Path:
    return _write_gguf(
        path,
        [
            ("general.architecture", "modern-bert"),
            ("general.tags", ["a", "b"]),
            ("modern-bert.context_length", 8192),
            ("modern-bert.attention.causal", False),
            ("modern-bert.decision.type", "laya"),
            ("modern-bert.decision.temperature.choice", 1.6),
            ("tokenizer.ggml.tokens", ["x"] * 3),
        ],
    )


def _kev_gguf(path: Path) -> Path:
    return _write_gguf(
        path,
        [
            ("general.architecture", "qwen35"),
            ("qwen35.context_length", 262144),
            ("qwen35.decision.type", "kev"),
        ],
    )


# --- temporary llama-server -------------------------------------------------------------------

_FAKE_SERVER = """#!{python}
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

record = os.environ["FAKE_LLAMA_DIR"]
mode = os.environ.get("FAKE_LLAMA_MODE", "ok")
with open(os.path.join(record, "argv"), "w") as fh:
    json.dump(sys.argv[1:], fh)
with open(os.path.join(record, "pid"), "w") as fh:
    fh.write(str(os.getpid()))
print("fake llama-server: loading model", file=sys.stderr, flush=True)
if mode == "exit":
    print("fake llama-server: failed to load model", file=sys.stderr, flush=True)
    sys.exit(3)
port = int(sys.argv[sys.argv.index("--port") + 1])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if mode == "never-ready":
            self._send(503, {{"error": {{"code": 503, "message": "Loading model"}}}})
        else:
            self._send(200, {{"status": "ok"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(os.path.join(record, "body"), "w") as fh:
            json.dump(body, fh)
        if mode == "400":
            self._send(400, {{"error": {{"code": 400, "message": "questions.d: bad", "type": "invalid_request_error"}}}})
        elif mode == "501":
            self._send(501, {{"error": {{"code": 501, "message": "not a decision model"}}}})
        elif mode == "500":
            self._send(500, {{"error": {{"code": 500, "message": "input (9000 tokens) is too large"}}}})
        elif mode == "garbage":
            data = b"not json"
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            with open(os.path.join(record, "response")) as fh:
                self._send(200, json.load(fh))


HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


@pytest.fixture
def fake_server(tmp_path, monkeypatch):
    prefix = tmp_path / "prefix"
    script = prefix / "bin" / "llama-server"
    script.parent.mkdir(parents=True)
    script.write_text(_FAKE_SERVER.format(python=sys.executable), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    record = tmp_path / "record"
    record.mkdir()
    (record / "response").write_text(json.dumps(_server_response()), encoding="utf-8")
    monkeypatch.setenv("FAKE_LLAMA_DIR", str(record))
    monkeypatch.delenv("FAKE_LLAMA_MODE", raising=False)
    monkeypatch.delenv(dispatch.VERBOSE_ENV, raising=False)
    weights = _laya_gguf(tmp_path / "Laya-Q8_0.gguf")
    return SimpleNamespace(prefix=prefix, record=record, weights=weights)


def _assert_stopped(record: Path) -> None:
    pid = int((record / "pid").read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        # A zombie still answers kill(0); reap it if it is our child.
        try:
            if os.waitpid(pid, os.WNOHANG) != (0, 0):
                return
        except ChildProcessError:
            return
        time.sleep(0.05)
    raise AssertionError(f"llama-server (pid {pid}) is still running")


# --- serve --------------------------------------------------------------------------------------


@pytest.fixture
def installed_decision(tmp_path, monkeypatch):
    prefix = tmp_path / "prefix"
    descriptor = (
        prefix
        / "share"
        / "conda-model"
        / "engines"
        / "llamacpp-engine"
        / engine_descriptor.DESCRIPTOR_FILENAME
    )
    descriptor.parent.mkdir(parents=True)
    shutil.copyfile(
        FIXTURES / "llamacpp-engine" / engine_descriptor.DESCRIPTOR_FILENAME,
        descriptor,
    )
    server = prefix / "bin" / "llama-server"
    server.parent.mkdir()
    server.write_text("")
    pointer_path = prefix / "share" / "conda-model" / "julia-1" / "conda-model.json"
    pointer_path.parent.mkdir(parents=True)
    weights = _laya_gguf(pointer_path.parent / "laya.gguf")
    pointer = {
        "schema_version": 2,
        "quant": "q8_0",
        "license": "Apache-2.0",
        "source_revision": "a" * 40,
        "files": [
            {
                "filename": weights.name,
                "source_url": "https://example.invalid/laya.gguf",
                "source_sha256": "b" * 64,
                "size_bytes": weights.stat().st_size,
            }
        ],
        "model_id": "julia-1",
        "task": "decision",
        "engine": "llamacpp-engine",
        "format": "gguf",
        "weights_subpath": weights.name,
        "engine_args": list(LAYA_ARGS),
    }
    pointer_path.write_text(json.dumps(pointer))
    monkeypatch.setattr(
        cli, "_load_pointer", lambda prefix, model: (str(pointer_path), pointer)
    )
    monkeypatch.setattr(
        subcommand,
        "_load_pointers",
        lambda prefix: {"julia-1": dict(pointer, _pointer_path=str(pointer_path))},
    )
    monkeypatch.setattr(cli, "_ensure_present", lambda *a, **k: str(weights))
    monkeypatch.setattr(subcommand, "_ensure_weights", lambda ptr: str(weights))
    return SimpleNamespace(
        prefix=prefix,
        pointer=pointer,
        pointer_path=pointer_path,
        weights=weights,
        server=server,
    )


def test_serve_adds_pointer_flags_after_auth_and_names_the_endpoint(
    installed_decision, monkeypatch, capsys
):
    env = installed_decision
    calls = []
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda argv, **kwargs: calls.append(argv) or SimpleNamespace(returncode=0),
    )
    status = dispatch.serve_model(
        str(env.prefix), env.pointer, "0.0.0.0", "9000", "secret", ["--threads", "4"]
    )
    assert status == 0
    assert calls == [
        [
            str(env.server),
            "-m",
            str(env.weights),
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--api-key",
            "secret",
            *LAYA_ARGS,
            "--threads",
            "4",
        ]
    ]
    assert (
        "serving on http://0.0.0.0:9000/v1/systemone (systemone/v1; Ctrl-C to stop)"
        in capsys.readouterr().err
    )


def test_text_serve_banner_uses_the_descriptor(installed_decision, monkeypatch, capsys):
    env = installed_decision
    pointer = dict(env.pointer, task="text-generation", engine_args=[])
    monkeypatch.setattr(
        dispatch.subprocess, "run", lambda argv, **k: SimpleNamespace(returncode=0)
    )
    assert (
        dispatch.serve_model(str(env.prefix), pointer, "127.0.0.1", "8080", None) == 0
    )
    assert "/v1 (openai; Ctrl-C to stop)" in capsys.readouterr().err


# --- dispatch tables and front ends -----------------------------------------------------------


def test_decision_on_llamacpp_resolves_to_its_runner_and_descriptor(installed_decision):
    env = installed_decision
    pointer = env.pointer
    assert (
        dispatch._run_handler_for(pointer, str(env.prefix))
        is dispatch._run_llamacpp_decision
    )
    entry = engine_descriptor.serve_entry(str(env.prefix), pointer)
    assert entry["endpoint"] == "/v1/systemone"
    assert entry["protocol"] == "systemone/v1"
    assert engine_descriptor.has_serve_path(str(env.prefix), pointer)
    assert dispatch.has_serve_path(str(env.prefix), pointer)
    assert (
        dispatch._run_handler_for({"engine": "llamacpp-engine"}, str(env.prefix))
        is dispatch._run_llamacpp
    )


@pytest.fixture
def gguf_decision_pointer(installed_decision):
    return installed_decision.pointer


def _raising(error):
    def handler(*args, **kwargs):
        raise error

    return handler


@pytest.mark.parametrize("engine", ["llamacpp-engine", "laya-engine"])
@pytest.mark.parametrize(
    "error,status,text",
    [
        (DecisionRequestError("questions.d: bad"), 2, "decide: questions.d: bad"),
        (DecisionEngineError("llama-server exited"), 1, "decide: llama-server exited"),
        (
            DecisionResponseError("no answers"),
            1,
            "decide: the engine returned an unusable answer: no answers",
        ),
    ],
)
def test_front_ends_report_typed_decision_errors(
    gguf_decision_pointer, monkeypatch, capsys, engine, error, status, text
):
    # Both decision engines raise the same typed errors, so both front ends report them alike.
    gguf_decision_pointer["engine"] = engine
    monkeypatch.setattr(
        dispatch, "_run_handler_for", lambda ptr, prefix: _raising(error)
    )
    monkeypatch.setattr(
        subcommand, "_run_handler_for", lambda ptr, prefix: _raising(error)
    )
    args = SimpleNamespace(
        choice=["d=a,b"],
        score=[],
        noul=[],
        ask=[],
        questions_file=None,
        decision_json=False,
    )

    assert cli._cmd_decide("/p", "julia-1", [STATE, "--choice", "d=a,b"], []) == status
    assert subcommand._cmd_decide("/p", "julia-1", args, STATE) == status
    err = capsys.readouterr().err
    assert f"cm {text}" in err
    assert f"conda model {text}" in err


@pytest.mark.parametrize("engine", ["llamacpp-engine", "laya-engine"])
def test_front_ends_report_a_serve_engine_error(
    gguf_decision_pointer, monkeypatch, capsys, engine
):
    gguf_decision_pointer["engine"] = engine
    monkeypatch.setattr(cli, "serve_entry", lambda *a: {})
    monkeypatch.setattr(subcommand, "serve_entry", lambda *a: {})
    monkeypatch.setattr(
        dispatch,
        "serve_model",
        _raising(DecisionEngineError("w.gguf is not a decision model")),
    )

    assert cli._cmd_serve("/p", "julia-1", "127.0.0.1", "8080", None, []) == 1
    assert subcommand._cmd_serve("/p", "julia-1", "127.0.0.1", "8080", None) == 1
    err = capsys.readouterr().err
    assert "cm serve: w.gguf is not a decision model" in err
    assert "conda model serve: w.gguf is not a decision model" in err


def _frontend_call(frontend, verb, env, extra=None):
    prefix = str(env.prefix)
    extra = list(extra or [])
    if verb == "serve":
        if frontend == "cli":
            return cli._cmd_serve(prefix, "julia-1", "127.0.0.1", "8080", "key", extra)
        return subcommand._cmd_serve(
            prefix, "julia-1", "127.0.0.1", "8080", "key", extra
        )
    if frontend == "cli":
        return cli._cmd_decide(prefix, "julia-1", [STATE, "--choice", "d=a,b"], extra)
    args = SimpleNamespace(
        choice=["d=a,b"],
        score=[],
        noul=[],
        ask=[],
        questions_file=None,
        decision_json=False,
    )
    return subcommand._cmd_decide(prefix, "julia-1", args, STATE, extra)


GUARD_CASES = [
    pytest.param(
        None,
        8192,
        LAYA_ARGS,
        DecisionEngineError,
        "not a decision model",
        None,
        id="not-decision",
    ),
    pytest.param(
        "kev",
        None,
        ["--ctx-size", "4096"],
        DecisionEngineArgsError,
        "no valid context length",
        "--ctx-size",
        id="missing-header-context",
    ),
    pytest.param(
        "kev",
        8192,
        [],
        DecisionEngineArgsError,
        "must contain --ctx-size",
        "--ctx-size",
        id="missing-context-arg",
    ),
    pytest.param(
        "lev",
        8192,
        ["--ctx-size", "8193"],
        DecisionEngineArgsError,
        "exceeds the GGUF header context",
        "--ctx-size",
        id="above-header",
    ),
]
for _kind in ("laya", "clef"):
    for _flag in ("--batch-size", "--ubatch-size"):
        for _missing in (True, False):
            _args = list(LAYA_ARGS)
            _index = _args.index(_flag)
            if _missing:
                del _args[_index : _index + 2]
            else:
                _args[_index + 1] = "2048"
            GUARD_CASES.append(
                pytest.param(
                    _kind,
                    8192,
                    _args,
                    DecisionEngineArgsError,
                    f"must contain {_flag}"
                    if _missing
                    else f"{_flag} must equal --ctx-size",
                    _flag,
                    id=f"{_kind}-{_flag.removeprefix('--')}-{'missing' if _missing else 'mismatched'}",
                )
            )


def _guard_header(env, kind, context):
    pairs = [("general.architecture", "synthetic")]
    if kind is not None:
        pairs.append(("synthetic.decision.type", kind))
    if context is not None:
        pairs.append(("synthetic.context_length", context))
    _write_gguf(env.weights, pairs)


@pytest.mark.parametrize("kind,context,args,error,message,field", GUARD_CASES)
def test_synthetic_header_guards_are_typed(
    installed_decision, kind, context, args, error, message, field
):
    env = installed_decision
    _guard_header(env, kind, context)
    with pytest.raises(error, match=message) as caught:
        llama_server.check_decision_engine_args(str(env.weights), args)
    if field is not None:
        assert caught.value.field == field
        assert caught.value.code == "invalid_decision_engine_args"


@pytest.mark.parametrize("format_label", ["gguf", "safetensors"])
@pytest.mark.parametrize("frontend", ["cli", "plugin"])
@pytest.mark.parametrize("verb", ["serve", "decide"])
@pytest.mark.parametrize("kind,context,args,error,message,field", GUARD_CASES)
def test_frontend_guards_refuse_before_any_spawn(
    installed_decision,
    monkeypatch,
    capsys,
    frontend,
    verb,
    kind,
    context,
    args,
    error,
    message,
    field,
    format_label,
):
    env = installed_decision
    env.pointer["format"] = format_label
    _guard_header(env, kind, context)
    env.pointer["engine_args"] = list(args)
    spawned = []
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(
        llama_server.subprocess, "Popen", lambda *a, **k: spawned.append(a)
    )
    assert _frontend_call(frontend, verb, env, LAYA_ARGS) == 1
    output = capsys.readouterr()
    assert spawned == []
    assert output.out == ""
    assert message in output.err
    assert str(env.pointer_path) in output.err


@pytest.mark.parametrize("frontend", ["cli", "plugin"])
@pytest.mark.parametrize("verb", ["serve", "decide"])
@pytest.mark.parametrize("fmt", ["safetensors", "mlx"])
@pytest.mark.parametrize("case", ["invalid-header", "invalid-args"])
def test_non_gguf_label_cannot_bypass_decision_guard(
    installed_decision, monkeypatch, capsys, frontend, verb, fmt, case
):
    env = installed_decision
    env.pointer["format"] = fmt
    if case == "invalid-header":
        env.weights.write_bytes(b"not a GGUF file")
        message = "not a GGUF file"
    else:
        env.pointer["engine_args"] = []
        message = "must contain --ctx-size"

    def forbidden(*args, **kwargs):
        pytest.fail("the decision guard must run before launching a server")

    monkeypatch.setattr(llama_server.subprocess, "Popen", forbidden)
    monkeypatch.setattr(dispatch.subprocess, "run", forbidden)
    assert _frontend_call(frontend, verb, env) == 1
    error = capsys.readouterr().err
    assert message in error
    assert str(env.pointer_path) in error


@pytest.mark.parametrize("frontend", ["cli", "plugin"])
def test_nondecision_decide_error_names_the_pointer(
    installed_decision, capsys, frontend, monkeypatch
):
    env = installed_decision
    _guard_header(env, None, 8192)
    monkeypatch.setattr(
        llama_server.subprocess,
        "Popen",
        lambda *a, **k: pytest.fail("guard must precede spawn"),
    )
    assert _frontend_call(frontend, "decide", env) == 1
    assert str(env.pointer_path) in capsys.readouterr().err


@pytest.mark.parametrize("format_label", ["gguf", "safetensors"])
@pytest.mark.parametrize("kind", ["kev", "lev"])
@pytest.mark.parametrize("frontend", ["cli", "plugin"])
@pytest.mark.parametrize("verb", ["serve", "decide"])
def test_decoder_context_only_pointer_passes_both_frontends(
    installed_decision, monkeypatch, kind, frontend, verb, format_label
):
    env = installed_decision
    env.pointer["format"] = format_label
    _guard_header(env, kind, 8192)
    env.pointer["engine_args"] = ["--ctx-size", "4096"]
    calls = []
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda argv, **k: calls.append(argv) or SimpleNamespace(returncode=0),
    )

    def run(prefix, weights, request, extra, **kwargs):
        calls.append(extra)
        return 0

    monkeypatch.setitem(dispatch._RUN_MODES, "systemone-server", run)
    monkeypatch.setattr(dispatch, "_run_llamacpp_decision", run)
    assert _frontend_call(frontend, verb, env) == 0
    assert len(calls) == 1
    assert calls[0][-2:] == ["--ctx-size", "4096"]
    assert "--batch-size" not in calls[0]
    assert "--ubatch-size" not in calls[0]


@pytest.mark.parametrize("frontend", ["cli", "plugin"])
@pytest.mark.parametrize("verb", ["serve", "decide"])
@pytest.mark.parametrize(
    "alias", [["-c", "16384"], ["-b", "1024"], ["-ub", "1024"], ["--ctx_size", "16384"]]
)
def test_pointer_alias_cannot_bypass_frontend_guard(
    installed_decision, monkeypatch, capsys, frontend, verb, alias
):
    env = installed_decision
    env.pointer["engine_args"] = [*LAYA_ARGS, *alias]
    spawned = []
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(
        llama_server.subprocess, "Popen", lambda *a, **k: spawned.append(a)
    )
    assert _frontend_call(frontend, verb, env) == 1
    assert spawned == []
    error = capsys.readouterr().err
    assert "exactly once" in error
    assert str(env.pointer_path) in error


@pytest.mark.parametrize("frontend", ["cli", "plugin"])
@pytest.mark.parametrize("verb", ["serve", "decide"])
def test_installed_pointer_alias_is_rejected_after_real_materialization(
    installed_decision, monkeypatch, capsys, frontend, verb
):
    env = installed_decision
    env.pointer["engine_args"] = [*LAYA_ARGS, "-ub", "1"]
    env.pointer["files"][0]["source_sha256"] = sha256(
        env.weights.read_bytes()
    ).hexdigest()
    env.pointer_path.write_text(json.dumps(env.pointer), encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "_ensure_present",
        lambda path, prefix, model: ensure.ensure_weights(path, prefix),
    )
    monkeypatch.setattr(
        subcommand,
        "_ensure_weights",
        lambda ptr: ensure.ensure_weights(ptr["_pointer_path"], str(env.prefix)),
    )
    spawned = []
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(
        llama_server.subprocess, "Popen", lambda *a, **k: spawned.append(a)
    )
    assert _frontend_call(frontend, verb, env) == 1
    assert spawned == []
    error = capsys.readouterr().err
    assert "exactly once" in error
    assert str(env.pointer_path) in error


@pytest.mark.parametrize("frontend", ["cli", "plugin"])
@pytest.mark.parametrize("verb", ["serve", "decide"])
def test_alias_guard_uses_the_renamed_descriptor_mode(
    installed_decision, monkeypatch, capsys, frontend, verb
):
    env = installed_decision
    descriptor_path = (
        env.prefix
        / "share"
        / "conda-model"
        / "engines"
        / "llamacpp-engine"
        / engine_descriptor.DESCRIPTOR_FILENAME
    )
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    descriptor["engine"] = "renamed-engine"
    renamed_path = (
        descriptor_path.parent.parent / "renamed-engine" / descriptor_path.name
    )
    renamed_path.parent.mkdir()
    renamed_path.write_text(json.dumps(descriptor), encoding="utf-8")
    env.pointer["engine"] = "renamed-engine"
    env.pointer["engine_args"] = [*LAYA_ARGS, "-c", "16384"]
    spawned = []
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(
        llama_server.subprocess, "Popen", lambda *a, **k: spawned.append(a)
    )
    assert _frontend_call(frontend, verb, env) == 1
    assert spawned == []
    assert "exactly once" in capsys.readouterr().err


@pytest.mark.parametrize("frontend", ["cli", "plugin"])
@pytest.mark.parametrize("verb", ["serve", "decide"])
@pytest.mark.parametrize(
    "option",
    [
        ["-hf", "other/model"],
        ["--hf_repo", "other/model"],
        ["-mu", "https://example.invalid/other.gguf"],
        ["--models-preset", "other.ini"],
        ["--override-kv", "synthetic.context_length=int:16384"],
        ["--unknown-option", "value"],
        ["--threads"],
        ["--threads", "--ctx-size=8192"],
        ["--gpu-layers", "${WEIGHTS}"],
    ],
)
def test_pointer_other_server_options_cannot_bypass_guard(
    installed_decision, monkeypatch, capsys, frontend, verb, option
):
    env = installed_decision
    env.pointer["engine_args"] = [*LAYA_ARGS, *option]
    spawned = []
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(
        llama_server.subprocess, "Popen", lambda *a, **k: spawned.append(a)
    )
    assert _frontend_call(frontend, verb, env) == 1
    assert spawned == []
    error = capsys.readouterr().err
    assert "engine_args" in error
    assert str(env.pointer_path) in error


@pytest.mark.parametrize("frontend", ["cli", "plugin"])
@pytest.mark.parametrize("verb", ["serve", "decide"])
@pytest.mark.parametrize(
    "extra",
    [
        ["--ctx-size", "16384", "--batch-size", "2"],
        ["-c", "16384", "-ub", "2"],
        ["-hf", "other/model"],
        ["--host", "0.0.0.0", "--port", "9001"],
    ],
)
def test_pointer_flags_are_the_source_of_truth_and_user_overrides_are_last(
    installed_decision, monkeypatch, frontend, verb, extra
):
    env = installed_decision
    calls = []
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda argv, **k: calls.append(argv) or SimpleNamespace(returncode=0),
    )

    def run(prefix, weights, request, args, **kwargs):
        assert weights == str(env.weights)
        calls.append(args)
        return 0

    monkeypatch.setitem(dispatch._RUN_MODES, "systemone-server", run)
    monkeypatch.setattr(dispatch, "_run_llamacpp_decision", run)
    assert _frontend_call(frontend, verb, env, extra) == 0
    assert len(calls) == 1
    assert calls[0][-len(LAYA_ARGS + extra) :] == LAYA_ARGS + extra
    assert "8192" not in calls[0]
    if verb == "serve":
        assert calls[0][7:9] == ["--api-key", "key"]
    assert env.pointer["engine_args"] == LAYA_ARGS


@pytest.mark.parametrize("engine", ["llamacpp", "llama.cpp", "llamacpp-engine"])
def test_install_sugar_selects_the_gguf_decision_build(engine):
    assert install._install_specs("laya-en-421m", engine=engine) == [
        "laya-en-421m[build=gguf_*]",
        "model-format=*=gguf*",
    ]
    assert install._install_specs("laya-en-421m", engine=engine, quant="q8_0") == [
        "laya-en-421m[build=gguf_q80_*]",
        "model-format=*=gguf*",
    ]
