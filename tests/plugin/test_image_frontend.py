import sys
from argparse import Namespace

import pytest
from conda_model_plugin import subcommand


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
