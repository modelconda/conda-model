import argparse
import os

import pytest
from conda_model_plugin import subcommand
from conda_model_runtime import dispatch


@pytest.mark.parametrize("verbose", [True, False])
def test_conda_model_run_verbose_flag(monkeypatch, verbose):
    monkeypatch.setenv(dispatch.VERBOSE_ENV, "0")
    parser = argparse.ArgumentParser()
    subcommand.configure_parser(parser)
    argv = ["run", "tiny", "Name", "colors"] + (["--verbose"] if verbose else [])
    args = parser.parse_args(argv)
    seen = {}
    monkeypatch.setattr(subcommand, "_target_prefix", lambda args: "/prefix")
    monkeypatch.setattr(subcommand.sys, "argv", ["conda", "model", *argv])
    monkeypatch.setattr(
        subcommand,
        "_cmd_run",
        lambda prefix, model, **kw: seen.update(kw, model=model) or 0,
    )

    assert subcommand.execute(args) == 0

    assert seen["text"] == "Name colors"
    assert os.environ[dispatch.VERBOSE_ENV] == ("1" if verbose else "0")
