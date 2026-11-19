from argparse import Namespace

import pytest
from conda_model_plugin import subcommand
from conda_model_runtime import decision

STATE = "Customer: I was charged twice for my order and nobody answers the phone."


def _plugin_args(**overrides):
    args = Namespace(
        choice=["department=billing,technical,shipping"],
        score=[],
        noul=[],
        ask=[],
        questions_file=None,
        decision_json=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


@pytest.fixture
def decision_pointer(monkeypatch):
    pointer = {"model_id": "laya-en-421m", "task": "decision", "engine": "laya-engine"}
    monkeypatch.setattr(
        subcommand,
        "_load_pointers",
        lambda prefix: {"laya-en-421m": dict(pointer, _pointer_path="ptr")},
    )
    return pointer


def test_plugin_run_and_decide_on_a_decision_model(decision_pointer, monkeypatch):
    calls = []

    def handler(prefix, weights, request, extra, *, as_json=False, model=None):
        calls.append((prefix, weights, request, extra, as_json, model))
        return 0

    monkeypatch.setattr(subcommand, "_run_handler_for", lambda pointer, prefix: handler)
    monkeypatch.setattr(subcommand, "_ensure_weights", lambda ptr: "/w")

    assert (
        subcommand._cmd_run("/p", "laya-en-421m", text=STATE, args=_plugin_args()) == 0
    )
    assert (
        subcommand._cmd_decide(
            "/p", "laya-en-421m", _plugin_args(decision_json=True), STATE, ["-x"]
        )
        == 0
    )
    request = decision.build_request(
        STATE, choices=["department=billing,technical,shipping"]
    )
    assert calls == [
        ("/p", "/w", request, [], False, "laya-en-421m"),
        ("/p", "/w", request, ["-x"], True, "laya-en-421m"),
    ]


def test_plugin_decide_validates_before_materializing(
    decision_pointer, monkeypatch, capsys
):
    monkeypatch.setattr(
        subcommand, "_run_handler_for", lambda pointer, prefix: lambda *a, **k: 0
    )
    monkeypatch.setattr(
        subcommand,
        "_ensure_weights",
        lambda ptr: (_ for _ in ()).throw(AssertionError("must not materialize")),
    )

    status = subcommand._cmd_decide(
        "/p", "laya-en-421m", _plugin_args(choice=["d=a,a"]), STATE
    )

    assert status == 2
    assert (
        "conda model decide: question 'd': the option 'a' appears twice"
        in capsys.readouterr().err
    )


def test_plugin_run_without_parsed_args_points_at_decide(
    decision_pointer, monkeypatch, capsys
):
    monkeypatch.setattr(
        subcommand, "_run_handler_for", lambda pointer, prefix: lambda *a, **k: 0
    )
    assert subcommand._cmd_run("/p", "laya-en-421m", text=STATE) == 2
    assert "conda model decide laya-en-421m" in capsys.readouterr().err


def test_plugin_parser_wires_decide_and_run_flags():
    import argparse

    parser = argparse.ArgumentParser()
    subcommand.configure_parser(parser)
    args = parser.parse_args(
        ["decide", "laya-en-421m", "charged", "twice", "--choice", "d=a,b", "--json"]
    )
    assert (args.cmd, args.state, args.choice, args.decision_json) == (
        "decide",
        ["charged", "twice"],
        ["d=a,b"],
        True,
    )
    run = parser.parse_args(["run", "laya-en-421m", "hi", "--noul", "r=It is."])
    assert (run.prompt, run.noul) == (["hi"], ["r=It is."])
