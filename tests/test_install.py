"""Exercise model installation through conda's parser and plugin dispatch."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from argparse import ArgumentParser
from typing import TYPE_CHECKING

import pytest
from conda.base.context import context, reset_context
from conda.cli.main import main_subshell
from conda.common.constants import NULL
from conda.exceptions import ArgumentError, conda_exception_handler
from conda_model_plugin import install, subcommand

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


@pytest.fixture
def install_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Callable[..., int]]:
    for name, value in {
        "CONDA_JSON": "false",
        "CONDA_QUIET": "false",
        "CONDA_ALWAYS_YES": "false",
        "CONDA_OFFLINE": "false",
        "CONDA_VERBOSITY": "0",
        "CONDA_DEBUG": "false",
        "CONDA_TRACE": "false",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["unrelated-host", "--", "--yes"])
    reset_context()
    prefix = str(tmp_path / "target")

    def invoke(*options: str) -> int:
        return main_subshell(
            "model", "install", "example-model", "--prefix", prefix, *options
        )

    yield invoke
    monkeypatch.undo()
    reset_context()


@pytest.fixture
def child_commands(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    commands: list[list[str]] = []

    def call(command: list[str]) -> int:
        commands.append(command)
        return 23

    monkeypatch.setattr(install.subprocess, "call", call)
    return commands


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, ["example-model"]),
        ({"fmt": "gguf"}, ["example-model[build=gguf_*]", "model-format=*=gguf*"]),
        (
            {"fmt": "gguf", "quant": "Q4_K_M"},
            ["example-model[build=gguf_q4km_*]", "model-format=*=gguf*"],
        ),
        ({"quant": "q8_0"}, ["example-model[build=*_q80_*]"]),
        (
            {"engine": "llama.cpp"},
            ["example-model[build=gguf_*]", "model-format=*=gguf*"],
        ),
        (
            {"engine": "mlx-engine"},
            ["example-model[build=mlx_*]", "model-format=*=mlx*"],
        ),
        (
            {"engine": "vllm"},
            ["example-model[build=gptq_*]", "model-format=*=gptq*"],
        ),
        (
            {"engine": "vllm", "fmt": "gptq"},
            ["example-model[build=gptq_*]", "model-format=*=gptq*"],
        ),
        (
            {"engine": "airllm"},
            ["example-model[build=safetensors_*]", "model-format=*=safetensors*"],
        ),
        (
            {"engine": "airllm-engine", "quant": "bf16"},
            [
                "example-model[build=safetensors_bf16_*]",
                "model-format=*=safetensors*",
            ],
        ),
    ],
    ids=[
        "default",
        "format",
        "format-quant",
        "quant",
        "llama",
        "mlx",
        "vllm",
        "gptq",
        "airllm",
        "airllm-bf16",
    ],
)
def test_install_specs(options: dict[str, str], expected: list[str]) -> None:
    assert install._install_specs("example-model", **options) == expected


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"engine": "unknown"}, "unknown engine"),
        ({"engine": "llamacpp", "fmt": "mlx"}, "contradicts"),
        ({"engine": "vllm", "fmt": "safetensors"}, "contradicts"),
        ({"engine": "airllm", "fmt": "gguf"}, "contradicts"),
    ],
    ids=[
        "unknown-engine",
        "contradictory-format",
        "unpublished-vllm-format",
        "airllm-gguf",
    ],
)
def test_invalid_selection_raises_conda_argument_error(
    options: dict[str, str], message: str
) -> None:
    with pytest.raises(ArgumentError, match=message):
        install._install_specs("example-model", **options)


@pytest.mark.parametrize(
    ("engine", "fmt"),
    [
        ("onnx", "onnx"),
        ("onnx-engine", "onnx"),
        ("whispercpp", "ggml"),
        ("whisper.cpp", "ggml"),
        ("whisper-cpp", "ggml"),
        ("whispercpp-engine", "ggml"),
        ("diffusers", "diffusers"),
        ("diffusers-engine", "diffusers"),
    ],
)
def test_roster_engine_aliases_select_published_formats(engine: str, fmt: str) -> None:
    assert install._install_specs("example-model", engine=engine) == [
        f"example-model[build={fmt}_*]",
        f"model-format=*={fmt}*",
    ]


@pytest.mark.parametrize("quant", ["IQ2_XS", "iq2_xs", "iq2xs"])
def test_iq2_quant_selection_uses_normalized_recipe_token(quant: str) -> None:
    assert install._install_specs("ling-mini-2.0", fmt="gguf", quant=quant) == [
        "ling-mini-2.0[build=gguf_iq2xs_*]",
        "model-format=*=gguf*",
    ]


def test_programmatic_dry_run_ignores_process_arguments(
    install_cli: Callable[..., int], child_commands: list[list[str]]
) -> None:
    assert install_cli("--dry-run") == 23

    (command,) = child_commands
    assert "--dry-run" in command
    assert "--yes" not in command
    assert command[-1] == "example-model"


def test_install_uses_current_python_to_run_conda(
    install_cli: Callable[..., int], child_commands: list[list[str]]
) -> None:
    assert install_cli("--dry-run") == 23

    (command,) = child_commands
    assert command[:4] == [sys.executable, "-m", "conda", "install"]


@pytest.mark.parametrize(
    "options",
    [
        ("second-model",),
        ("--", "--dry-run"),
        ("--name", "conflicting-target"),
        ("--unknown-install-option",),
    ],
    ids=["extra-model", "removed-passthrough", "conflicting-target", "unknown-option"],
)
def test_invalid_arguments_never_launch_conda(
    install_cli: Callable[..., int],
    child_commands: list[list[str]],
    options: tuple[str, ...],
) -> None:
    with pytest.raises(SystemExit) as exc:
        install_cli(*options)

    assert exc.value.code == 2
    assert not child_commands


@pytest.mark.parametrize(
    ("options", "forwarded"),
    [
        (("--json",), ("--json",)),
        (("--offline",), ("--offline",)),
        (("--yes", "--quiet"), ("--yes", "--quiet")),
        (("-vv",), ("--verbose", "--verbose")),
        (("--solver", "classic"), ("--solver", "classic")),
        (("--console", "classic"), ("--console", "classic")),
        (("--insecure",), ("--insecure",)),
        (("--use-index-cache",), ("--use-index-cache",)),
        (("--no-lock",), ("--no-lock",)),
        (("--no-repodata-use-zst",), ("--no-repodata-use-zst",)),
        (("--repodata-use-zst",), ("--repodata-use-zst",)),
        (
            ("-c", "first", "-c", "second", "--override-channels"),
            ("--channel", "first", "--channel", "second", "--override-channels"),
        ),
        (
            ("--repodata-fn", "first.json", "--repodata-fn", "second.json"),
            ("--repodata-fn", "first.json", "--repodata-fn", "second.json"),
        ),
    ],
    ids=[
        "json",
        "offline",
        "prompt",
        "verbose",
        "solver",
        "console",
        "insecure",
        "index-cache",
        "no-lock",
        "no-zst",
        "zst",
        "channels",
        "repodata",
    ],
)
def test_native_options_are_forwarded(
    install_cli: Callable[..., int],
    child_commands: list[list[str]],
    options: tuple[str, ...],
    forwarded: tuple[str, ...],
) -> None:
    assert install_cli(*options) == 23

    (command,) = child_commands
    start = command.index(forwarded[0])
    assert tuple(command[start : start + len(forwarded)]) == forwarded
    assert command[-1] == "example-model"


def test_unspecified_null_options_are_not_forwarded(
    install_cli: Callable[..., int], child_commands: list[list[str]]
) -> None:
    assert install_cli() == 23

    (command,) = child_commands
    assert all(isinstance(value, str) for value in command)
    assert not {
        "--yes",
        "--json",
        "--offline",
        "--insecure",
        "--no-repodata-use-zst",
    }.intersection(command)
    parser = ArgumentParser()
    subcommand.configure_parser(parser)
    args = parser.parse_args(["install", "example-model"])
    assert args.json is NULL
    assert args.yes is NULL
    assert args.repodata_use_zst is NULL


@pytest.mark.parametrize(
    ("setting", "option"),
    [
        ("CONDA_JSON", "--json"),
        ("CONDA_ALWAYS_YES", "--yes"),
        ("CONDA_QUIET", "--quiet"),
        ("CONDA_OFFLINE", "--offline"),
    ],
    ids=["json", "yes", "quiet", "offline"],
)
def test_effective_context_settings_are_forwarded(
    install_cli: Callable[..., int],
    child_commands: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    option: str,
) -> None:
    monkeypatch.setenv(setting, "true")

    assert install_cli() == 23
    assert option in child_commands[0]


def test_global_json_is_forwarded(
    install_cli: Callable[..., int], child_commands: list[list[str]]
) -> None:
    assert (
        main_subshell("--json", "model", "install", "example-model", "--dry-run") == 23
    )
    assert "--json" in child_commands[0]


def test_selection_errors_are_json(
    install_cli: Callable[..., int],
    child_commands: list[list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = conda_exception_handler(
        install_cli, "--json", "--format", "mlx", "--engine", "llamacpp"
    )

    assert result == 2
    output = json.loads(capsys.readouterr().out)
    assert output["exception_name"] == "ArgumentError"
    assert "contradicts" in output["message"]
    assert not child_commands


def test_real_child_dry_run_emits_json_without_installing(
    tmp_path: Path, install_cli: Callable[..., int]
) -> None:
    channel = tmp_path / "channel"
    package_dir = channel / "noarch"
    package_dir.mkdir(parents=True)
    record: dict[str, object] = {
        "name": "example-model",
        "version": "1.0",
        "build": "gguf_q40_test_0",
        "build_number": 0,
        "subdir": "noarch",
        "noarch": "generic",
        "depends": [],
    }
    filename = "example-model-1.0-gguf_q40_test_0.tar.bz2"
    package = package_dir / filename
    with tarfile.open(package, "w:bz2") as archive:
        for name, content in {
            "info/index.json": json.dumps(record).encode(),
            "info/files": b"share/example-model.txt\n",
            "share/example-model.txt": b"example model package\n",
        }.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    content = package.read_bytes()
    record.update(
        size=len(content),
        md5=hashlib.md5(content).hexdigest(),
        sha256=hashlib.sha256(content).hexdigest(),
    )
    for subdir, packages in (("noarch", {filename: record}), (context.subdir, {})):
        target = channel / subdir
        target.mkdir(exist_ok=True)
        (target / "repodata.json").write_text(json.dumps({"packages": packages}))
    prefix = tmp_path / "prefix"
    metadata = prefix / "conda-meta"
    metadata.mkdir(parents=True)
    (metadata / "history").write_text("")
    env = os.environ.copy()
    env["CONDA_PKGS_DIRS"] = str(tmp_path / "pkgs")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "conda",
            "model",
            "install",
            "example-model",
            "--prefix",
            str(prefix),
            "--channel",
            channel.as_uri(),
            "--override-channels",
            "--solver",
            "classic",
            "--offline",
            "--dry-run",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    output = json.loads(result.stdout)
    assert output["success"] is True
    assert [record["name"] for record in output["actions"]["LINK"]] == ["example-model"]
    assert not (prefix / "share" / "example-model.txt").exists()
    assert not list(metadata.glob("example-model-*.json"))


@pytest.mark.parametrize(
    "fmt", ["gguf", "GGUF", " GGUF "], ids=["lower", "upper", "padded"]
)
@pytest.mark.parametrize(
    "engine", [None, "llamacpp"], ids=["format-only", "with-engine"]
)
def test_format_is_normalized_through_parser(
    install_cli: Callable[..., int],
    child_commands: list[list[str]],
    fmt: str,
    engine: str | None,
) -> None:
    options = ["--format", fmt]
    if engine is not None:
        options.extend(("--engine", engine))

    assert install_cli(*options) == 23
    assert child_commands[0][-2:] == [
        "example-model[build=gguf_*]",
        "model-format=*=gguf*",
    ]


@pytest.mark.parametrize("fmt", ["", "   "], ids=["empty", "blank"])
def test_empty_format_never_launches_conda(
    install_cli: Callable[..., int], child_commands: list[list[str]], fmt: str
) -> None:
    with pytest.raises(ArgumentError, match="--format must not be empty"):
        install_cli("--format", fmt)

    assert not child_commands
