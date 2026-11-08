"""Decisions on llama.cpp: the request/response contract additions, the GGUF header reader, the
temporary llama-server, and the front ends' typed error handling."""

from __future__ import annotations

import importlib
import json
import os
import re
import stat
import struct
import sys
import time
import urllib.request
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from conda_model_plugin import install, subcommand
from conda_model_runtime import cli, decision, dispatch, llama_server
from conda_model_runtime.exceptions import (
    DecisionEngineError,
    DecisionRequestError,
    DecisionResponseError,
)
from conda_model_runtime.progress import ERASE_LINE

from tests.helpers import Terminal

if TYPE_CHECKING:
    from pathlib import Path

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


def test_limits_per_engine():
    assert decision.limits_for("llamacpp-engine") == (255, 10)
    assert decision.limits_for("laya-engine") == (255, None)
    assert decision.limits_for("unknown-engine").max_score_levels is None


def test_check_limits_rejects_more_than_ten_score_levels_for_llamacpp():
    levels = ",".join(str(i) for i in range(11))
    request = _request(choices=[], scores=[f"s={levels}"])

    decision.check_limits(request, "laya-engine")
    with pytest.raises(DecisionRequestError, match="at most 10 score levels, got 11"):
        decision.check_limits(request, "llamacpp-engine")


def test_systemone_body_turns_choice_lists_into_objects_and_keeps_the_request():
    request = _full_request()
    original = json.loads(json.dumps(request))

    body = decision.systemone_body(request)

    assert body["questions"]["department"]["criteria"] == {
        "billing": None,
        "technical": None,
        "shipping": None,
    }
    # Score levels stay a list (llama-server's shape), nouls are untouched.
    assert body["questions"]["urgency"] == request["questions"]["urgency"]
    assert body["questions"]["angry"] == request["questions"]["angry"]
    assert request == original


def test_systemone_body_keeps_object_criteria():
    request = decision.validate_request(
        {
            "state": STATE,
            "questions": {
                "d": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"billing": "money", "shipping": None},
                }
            },
        }
    )

    assert decision.systemone_body(request) == request


def test_structured_choice_descriptions_validate_and_reach_the_body_unchanged():
    criteria = {
        "billing": {"covers": ["refunds", "charges"], "priority": 1},
        "technical": ["outage", "bug"],
        "shipping": 3,
        "other": None,
    }
    request = decision.validate_request(
        {
            "state": STATE,
            "questions": {
                "d": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": criteria,
                }
            },
        }
    )

    assert decision.systemone_body(request)["questions"]["d"]["criteria"] == criteria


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


def test_systemone_body_lowercases_noul_keys_and_keeps_the_request():
    request = _noul_request({"TRUE": "a", "False": "b"})
    original = json.loads(json.dumps(request))

    body = decision.systemone_body(request)

    assert body["questions"]["angry"]["criteria"] == {"true": "a", "false": "b"}
    assert request == original


@pytest.mark.parametrize(
    "criteria,same",
    [
        ({"true": "a", "TRUE": "b"}, "'true' and 'TRUE'"),
        # Only the colliding keys are named, not the unique 'true'.
        ({"False": "a", "false": "b", "true": "c"}, "'False' and 'false'"),
        (
            {"true": "a", "True": "b", "false": "c", "FALSE": "d"},
            "'true' and 'True'; 'false' and 'FALSE'",
        ),
    ],
)
def test_validation_refuses_noul_keys_that_differ_only_in_case(criteria, same):
    # Refused for every engine before anything is sent, so lowercasing in systemone_body can
    # never merge two keys and drop a description.
    with pytest.raises(DecisionRequestError) as caught:
        _noul_request(criteria)
    assert str(caught.value) == (
        f"question 'angry': criteria keys are case-insensitive, so {same} are the same key; "
        "give each key once"
    )


def test_server_response_with_extra_fields_and_no_noul_confidence_validates():
    response = _server_response()

    assert decision.validate_response(_full_request(), response) is response
    assert response["usage"] == {"input_tokens": 125, "output_tokens": 0}


def test_noul_confidence_if_present_must_be_a_probability():
    response = _server_response()
    response["answers"]["angry"]["confidence"] = 2

    with pytest.raises(DecisionResponseError, match="confidence is not in"):
        decision.validate_response(_full_request(), response)


def test_table_derives_a_noul_confidence_from_its_probability():
    table = decision.format_response(_server_response(), _full_request())

    angry = next(line for line in table.splitlines() if line.startswith("angry"))
    # |2 * 0.8317 - 1| = 0.66
    assert angry.split() == ["angry", "true", "0.66", "true=0.83", "false=0.17"]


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


def test_reads_the_decision_header(tmp_path):
    info = llama_server.read_decision_info(str(_laya_gguf(tmp_path / "laya.gguf")))

    assert info == ("modern-bert", "laya", 8192)


def test_laya_type_gets_a_whole_prompt_batch(tmp_path):
    args = llama_server.decision_server_args(str(_laya_gguf(tmp_path / "laya.gguf")))

    assert args == [
        "--ctx-size",
        "8192",
        "--batch-size",
        "8192",
        "--ubatch-size",
        "8192",
    ]


def test_decoder_types_keep_default_batches_and_a_capped_context(tmp_path):
    args = llama_server.decision_server_args(str(_kev_gguf(tmp_path / "kev.gguf")))

    assert args == ["--ctx-size", str(llama_server.MAX_CONTEXT)]


def test_a_text_model_is_not_a_decision_model(tmp_path):
    path = _write_gguf(
        tmp_path / "qwen.gguf",
        [("general.architecture", "qwen2"), ("qwen2.context_length", 32768)],
    )

    with pytest.raises(DecisionEngineError, match="qwen.gguf is not a decision model"):
        llama_server.decision_server_args(str(path))


@pytest.mark.parametrize(
    "content,message",
    [
        (b"PK\x03\x04", "is not a GGUF file"),
        (b"GGUF\x03\x00", "is not a valid GGUF file"),
        (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _gguf_string("k"), "valid GGUF"),
    ],
)
def test_malformed_files_are_engine_errors(tmp_path, content, message):
    path = tmp_path / "bad.gguf"
    path.write_bytes(content)

    with pytest.raises(DecisionEngineError, match=message):
        llama_server.read_decision_info(str(path))


def test_missing_file_is_an_engine_error(tmp_path):
    with pytest.raises(DecisionEngineError, match="could not read the model file"):
        llama_server.read_decision_info(str(tmp_path / "absent.gguf"))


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


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
def test_run_converts_the_request_and_prints_a_table(fake_server, capsys):
    request = _full_request()

    status = dispatch._run_llamacpp_decision(
        str(fake_server.prefix),
        str(fake_server.weights),
        request,
        ["--threads", "2"],
        model="laya-en-421m",
    )

    assert status == 0
    body = json.loads((fake_server.record / "body").read_text())
    assert body == decision.systemone_body(request)
    argv = json.loads((fake_server.record / "argv").read_text())
    assert argv[:2] == ["-m", str(fake_server.weights)]
    assert argv[2:4] == ["--host", "127.0.0.1"]
    assert argv[6:] == [
        "--ctx-size",
        "8192",
        "--batch-size",
        "8192",
        "--ubatch-size",
        "8192",
        "--threads",
        "2",
    ]
    captured = capsys.readouterr()
    # stdout carries only the table; off a terminal stderr carries only the ✓ summary (the
    # server's log is captured), in the Laya adapter's shape.
    assert captured.out.splitlines()[0].split()[:2] == ["QUESTION", "ANSWER"]
    assert captured.out.splitlines()[1].split()[:3] == ["department", "billing", "0.97"]
    assert len(captured.out.splitlines()) == 4
    assert re.fullmatch(
        r"✓ laya-en-421m  3 questions answered in \d+s\n", captured.err
    ), captured.err
    _assert_stopped(fake_server.record)


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
def test_the_summary_falls_back_to_the_gguf_name_and_counts_one_question(
    fake_server, capsys
):
    request = _request()

    status = dispatch._run_llamacpp_decision(
        str(fake_server.prefix), str(fake_server.weights), request, as_json=True
    )

    assert status == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == _server_response()
    assert re.fullmatch(r"✓ Laya-Q8_0  1 question answered in \d+s\n", captured.err)


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
def test_a_terminal_shows_a_live_line_then_the_summary(
    fake_server, monkeypatch, capsys
):
    monkeypatch.setenv("NO_COLOR", "1")
    terminal = Terminal()
    monkeypatch.setattr(sys, "stderr", terminal)

    status = dispatch._run_llamacpp_decision(
        str(fake_server.prefix),
        str(fake_server.weights),
        _request(),
        model="laya-en-421m",
    )

    assert status == 0
    frames = [frame for frame in terminal.getvalue().split(ERASE_LINE) if frame]
    assert any(
        frame.startswith("laya-en-421m", 2) and "loading model" in frame
        for frame in frames
    )
    assert re.fullmatch(r"✓ laya-en-421m  1 question answered in \d+s\n", frames[-1])
    assert capsys.readouterr().out.splitlines()[0].split()[:2] == ["QUESTION", "ANSWER"]


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
def test_verbose_shows_the_server_log_and_no_status_line(
    fake_server, monkeypatch, capfd
):
    monkeypatch.setenv(dispatch.VERBOSE_ENV, "1")

    status = dispatch._run_llamacpp_decision(
        str(fake_server.prefix),
        str(fake_server.weights),
        _request(),
        as_json=True,
        model="laya-en-421m",
    )

    assert status == 0
    captured = capfd.readouterr()
    assert json.loads(captured.out) == _server_response()
    assert "fake llama-server: loading model" in captured.err
    assert "✓" not in captured.err


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
def test_proxy_settings_do_not_reach_the_local_server(fake_server, monkeypatch, capsys):
    # An unroutable proxy and no NO_PROXY: the health poll and the POST must bypass it.
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    # Openers read the proxy environment when they are built: drop urllib's cached global opener
    # and rebuild the module's, so both see the proxy settings above.
    monkeypatch.setattr(urllib.request, "_opener", None)
    importlib.reload(llama_server)
    try:
        status = dispatch._run_llamacpp_decision(
            str(fake_server.prefix), str(fake_server.weights), _request(), as_json=True
        )
    finally:
        monkeypatch.undo()
        importlib.reload(llama_server)

    assert status == 0
    assert json.loads(capsys.readouterr().out) == _server_response()
    _assert_stopped(fake_server.record)


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
def test_run_json_prints_the_server_response(fake_server, capsys):
    status = dispatch._run_llamacpp_decision(
        str(fake_server.prefix),
        str(fake_server.weights),
        _full_request(),
        as_json=True,
    )

    assert status == 0
    assert json.loads(capsys.readouterr().out) == _server_response()


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
@pytest.mark.parametrize(
    "mode,error,message",
    [
        ("400", DecisionRequestError, "^questions.d: bad$"),
        ("501", DecisionEngineError, "Laya-Q8_0.gguf is not a decision model"),
        ("500", DecisionEngineError, "HTTP 500.*too large.*go after --"),
        ("garbage", DecisionResponseError, "invalid JSON"),
    ],
)
def test_server_errors_are_typed(
    fake_server, monkeypatch, capsys, mode, error, message
):
    monkeypatch.setenv("FAKE_LLAMA_MODE", mode)

    with pytest.raises(error, match=message):
        dispatch._run_llamacpp_decision(
            str(fake_server.prefix), str(fake_server.weights), _request()
        )

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "✓" not in captured.err  # no summary for a decision that failed
    _assert_stopped(fake_server.record)


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
def test_an_answer_that_misses_a_question_is_a_response_error(fake_server):
    response = _server_response()
    del response["answers"]["angry"]
    (fake_server.record / "response").write_text(json.dumps(response))

    with pytest.raises(DecisionResponseError, match="did not answer question 'angry'"):
        dispatch._run_llamacpp_decision(
            str(fake_server.prefix), str(fake_server.weights), _full_request()
        )


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
def test_an_early_exit_quotes_the_server_log(fake_server, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_MODE", "exit")

    with pytest.raises(DecisionEngineError) as caught:
        dispatch._run_llamacpp_decision(
            str(fake_server.prefix), str(fake_server.weights), _request()
        )

    message = str(caught.value)
    assert "exited while loading Laya-Q8_0.gguf (exit status 3)" in message
    assert "fake llama-server: failed to load model" in message


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
def test_a_server_that_never_becomes_ready_is_stopped(fake_server, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_MODE", "never-ready")
    server = llama_server.TransientServer(
        str(fake_server.prefix / "bin" / "llama-server"),
        str(fake_server.weights),
        boot_timeout=1.5,
    )

    with pytest.raises(DecisionEngineError, match="did not become ready within 2s"):
        with server:
            pass

    _assert_stopped(fake_server.record)


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
def test_limits_are_checked_before_the_server_starts(fake_server):
    levels = ",".join(str(i) for i in range(11))

    with pytest.raises(DecisionRequestError, match="at most 10 score levels"):
        dispatch._run_llamacpp_decision(
            str(fake_server.prefix),
            str(fake_server.weights),
            _request(choices=[], scores=[f"s={levels}"]),
        )

    assert not (fake_server.record / "argv").exists()


@pytest.mark.posix(reason="the fake llama-server is a POSIX script")
def test_a_text_gguf_is_refused_before_the_server_starts(fake_server, tmp_path):
    text = _write_gguf(tmp_path / "qwen.gguf", [("general.architecture", "qwen2")])

    with pytest.raises(DecisionEngineError, match="not a decision model"):
        dispatch._run_llamacpp_decision(str(fake_server.prefix), str(text), _request())

    assert not (fake_server.record / "argv").exists()


def test_missing_llama_server_is_an_engine_error(tmp_path):
    with pytest.raises(DecisionEngineError, match="llama-server not found"):
        dispatch._run_llamacpp_decision(str(tmp_path), "/w.gguf", _request())


# --- serve --------------------------------------------------------------------------------------


def test_serve_adds_the_model_flags_and_names_the_endpoint(
    tmp_path, monkeypatch, capsys
):
    server = tmp_path / "bin" / "llama-server"
    server.parent.mkdir()
    server.write_text("")
    weights = _laya_gguf(tmp_path / "laya.gguf")
    calls = []
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda argv, **kwargs: calls.append(argv) or SimpleNamespace(returncode=0),
    )

    status = dispatch._serve_llamacpp_decision(
        str(tmp_path), str(weights), "0.0.0.0", "9000", "secret", ["--threads", "4"]
    )

    assert status == 0
    assert calls == [
        [
            str(server),
            "-m",
            str(weights),
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--api-key",
            "secret",
            "--ctx-size",
            "8192",
            "--batch-size",
            "8192",
            "--ubatch-size",
            "8192",
            "--threads",
            "4",
        ]
    ]
    assert (
        "serving on http://0.0.0.0:9000/v1/systemone (systemone"
        in capsys.readouterr().err
    )


def test_text_serve_banner_is_unchanged(tmp_path, monkeypatch, capsys):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-server").write_text("")
    monkeypatch.setattr(
        dispatch.subprocess, "run", lambda argv, **k: SimpleNamespace(returncode=0)
    )

    assert dispatch._serve_llamacpp(str(tmp_path), "/w", "127.0.0.1", "8080", None) == 0
    assert "/v1 (OpenAI-compatible; Ctrl-C to stop)" in capsys.readouterr().err


# --- dispatch tables and front ends -----------------------------------------------------------


def test_decision_on_llamacpp_resolves_to_its_own_handlers():
    pointer = {"task": "decision", "engine": "llamacpp-engine"}

    assert dispatch._run_handler_for(pointer) is dispatch._run_llamacpp_decision
    assert dispatch._serve_handler_for(pointer) is dispatch._serve_llamacpp_decision
    # Text generation on the same engine is untouched.
    assert dispatch._run_handler_for({"engine": "llamacpp-engine"}) is (
        dispatch._run_llamacpp
    )


@pytest.fixture
def gguf_decision_pointer(monkeypatch):
    pointer = {
        "model_id": "julia-1",
        "task": "decision",
        "engine": "llamacpp-engine",
        "format": "gguf",
    }
    monkeypatch.setattr(cli, "_load_pointer", lambda prefix, model: ("ptr", pointer))
    monkeypatch.setattr(
        subcommand,
        "_load_pointers",
        lambda prefix: {"julia-1": dict(pointer, _pointer_path="ptr")},
    )
    monkeypatch.setattr(cli, "_ensure_present", lambda *a, **k: "/w.gguf")
    monkeypatch.setattr(subcommand, "_ensure_weights", lambda ptr: "/w.gguf")
    return pointer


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
    monkeypatch.setitem(dispatch._TASK_RUNNERS, ("decision", engine), _raising(error))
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
    monkeypatch.setitem(
        dispatch._TASK_SERVERS,
        ("decision", engine),
        _raising(DecisionEngineError("w.gguf is not a decision model")),
    )

    assert cli._cmd_serve("/p", "julia-1", "127.0.0.1", "8080", None, []) == 1
    assert subcommand._cmd_serve("/p", "julia-1", "127.0.0.1", "8080", None) == 1
    err = capsys.readouterr().err
    assert "cm serve: w.gguf is not a decision model" in err
    assert "conda model serve: w.gguf is not a decision model" in err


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
