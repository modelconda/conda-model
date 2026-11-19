import sys
from argparse import Namespace

import pytest
from conda_model_plugin import subcommand

from tests.helpers import ADAPTER_ENGINE, adapter_descriptor, install_descriptor


@pytest.fixture
def image_model(monkeypatch):
    pointer = {
        "model_id": "tiny-image",
        "task": "text-to-image",
        "engine": "diffusers-engine",
    }
    calls = []
    monkeypatch.setattr(
        subcommand,
        "_load_pointers",
        lambda prefix: {"tiny-image": dict(pointer, _pointer_path="ptr")},
    )
    monkeypatch.setattr(subcommand, "_ensure_weights", lambda ptr, **k: "/w")
    monkeypatch.setattr(
        subcommand,
        "_run_handler_for",
        lambda pointer, prefix: lambda *args: calls.append(args) or 0,
    )
    return calls


def test_plugin_run_passes_prompt_and_output(image_model):
    assert subcommand._cmd_run("/p", "tiny-image", text="a fox", output="fox.png") == 0
    assert image_model == [("/p", "/w", "a fox", "fox.png", [])]


def test_plugin_run_needs_a_prompt(image_model, capsys):
    assert subcommand._cmd_run("/p", "tiny-image", text="") == 2
    assert "text-to-image model -- it needs a prompt" in capsys.readouterr().err


def test_plugin_run_refuses_output_for_other_tasks(monkeypatch, capsys):
    pointer = {"task": "text-generation", "engine": "llamacpp-engine"}
    monkeypatch.setattr(
        subcommand,
        "_load_pointers",
        lambda prefix: {"tiny-image": dict(pointer, _pointer_path="ptr")},
    )
    monkeypatch.setattr(
        subcommand, "_run_handler_for", lambda pointer, prefix: lambda *a: 0
    )
    monkeypatch.setattr(
        subcommand,
        "_ensure_weights",
        lambda ptr, **k: (_ for _ in ()).throw(AssertionError("must not fetch")),
    )

    assert subcommand._cmd_run("/p", "tiny-image", text="hi", output="x.png") == 2
    assert "only for text-to-image models" in capsys.readouterr().err


def test_plugin_execute_reads_the_output_flag(image_model, monkeypatch):
    monkeypatch.setattr(subcommand, "_target_prefix", lambda args: "/p")
    monkeypatch.setattr(sys, "argv", ["conda", "model", "run", "tiny-image", "fox"])
    args = Namespace(
        cmd="run",
        model="tiny-image",
        prompt=["fox"],
        prompt_opt=None,
        image=None,
        audio=None,
        image_output="out.png",
        model_verbose=False,
    )

    assert subcommand.execute(args) == 0
    assert image_model == [("/p", "/w", "fox", "out.png", [])]


def test_plugin_chat_and_serve_refuse_an_image_model(monkeypatch, capsys, tmp_path):
    install_descriptor(tmp_path, adapter_descriptor("text-to-image"))
    pointer = {"model_id": "m", "task": "text-to-image", "engine": ADAPTER_ENGINE}
    monkeypatch.setattr(
        subcommand,
        "_load_pointers",
        lambda prefix: {"m": dict(pointer, _pointer_path="ptr")},
    )
    monkeypatch.setattr(
        subcommand,
        "_ensure_weights",
        lambda ptr, **k: (_ for _ in ()).throw(AssertionError("must not materialize")),
    )

    assert subcommand._cmd_chat(str(tmp_path), "m") == 2
    err = capsys.readouterr().err
    assert "text-to-image model -- there's no chat mode" in err
    assert 'conda model run m "a red fox in snow"' in err
    assert "vision" not in err

    assert subcommand._cmd_serve(str(tmp_path), "m", "127.0.0.1", "8080", None) == 1
    assert "has no serve path" in capsys.readouterr().err
