import builtins
import os
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from types import SimpleNamespace

import conda_model_plugin
import pytest
from conda.plugins.types import (
    CondaPostCommand,
    CondaPostSolve,
    CondaPreTransactionAction,
    CondaSubcommand,
    CondaVirtualPackage,
)
from conda_model_plugin import gpu_mem, subcommand, vram_gate
from conda_model_runtime import cli, dispatch

from tests.helpers import ADAPTER_ENGINE, adapter_descriptor, install_descriptor

ROOT = Path(__file__).resolve().parents[2]


def _record(name: str, floor: str | None = None):
    constraints = [f"__gpu_mem {floor}"] if floor else []
    return SimpleNamespace(name=name, constrains=constraints, depends=[])


def test_plugin_entrypoint_import_is_lazy():
    code = """
import sys
import conda_model_plugin

helpers = {
    name
    for name in sys.modules
    if name.startswith("conda_model_plugin.")
}
assert not helpers, helpers
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "plugin")

    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_hooks_use_public_typed_payloads(monkeypatch):
    monkeypatch.setattr(gpu_mem, "detect_vram_gib", lambda: "8")

    assert isinstance(
        next(conda_model_plugin.conda_virtual_packages()), CondaVirtualPackage
    )
    assert isinstance(next(conda_model_plugin.conda_post_solves()), CondaPostSolve)
    assert isinstance(
        next(conda_model_plugin.conda_pre_transaction_actions()),
        CondaPreTransactionAction,
    )
    assert isinstance(next(conda_model_plugin.conda_post_commands()), CondaPostCommand)
    assert isinstance(next(conda_model_plugin.conda_subcommands()), CondaSubcommand)


def test_optional_hook_import_failures_do_not_abort(monkeypatch):
    real_import = builtins.__import__

    def fail_optional_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in {"vram_gate", "gc", "announce"}:
            raise ImportError(name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fail_optional_import)

    assert conda_model_plugin._vram_gate_post_solve("repodata.json", (), ()) is None
    assert conda_model_plugin._gc_action("install") is None

    from conda_model_plugin.prefetch import PrefetchWeightsAction

    action = object.__new__(PrefetchWeightsAction)
    assert action.execute() is None


def test_native_metal_detector_uses_recommended_working_set(monkeypatch):
    class Function:
        def __init__(self, result):
            self.result = result

        def __call__(self, *args):
            return self.result

    metal = SimpleNamespace(MTLCreateSystemDefaultDevice=Function(1))
    objc = SimpleNamespace(
        sel_registerName=Function(2),
        objc_msgSend=Function(8 * 1024**3),
    )

    import ctypes
    import ctypes.util

    monkeypatch.setattr(gpu_mem.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(gpu_mem.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: name)
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda path: metal if path == "Metal" else objc,
    )

    assert gpu_mem._from_metal() == "8"


def test_stricter_same_name_vram_update_is_gated(monkeypatch):
    old = _record("same-model", ">=4")
    new = _record("same-model", ">=32")
    monkeypatch.setattr(vram_gate.gpu_mem, "detect_vram_gib", lambda: "8")

    message = vram_gate.check([new], [old])

    assert message is not None
    assert "same-model" in message


def test_same_name_vram_replacements_use_the_new_floor(monkeypatch):
    monkeypatch.setattr(vram_gate.gpu_mem, "detect_vram_gib", lambda: "8")

    assert vram_gate.check([_record("model", ">=16")], [_record("model", ">=16")])
    assert vram_gate.check([_record("model", ">=12")], [_record("model", ">=16")])
    assert (
        vram_gate.check([_record("model", ">=8")], [_record("model", ">=16")]) is None
    )


def test_non_finite_vram_override_is_ignored(monkeypatch):
    monkeypatch.setattr(
        gpu_mem,
        "_from_nvml",
        lambda: (_ for _ in ()).throw(AssertionError("override must be authoritative")),
    )
    monkeypatch.setattr(
        gpu_mem,
        "_from_metal",
        lambda: (_ for _ in ()).throw(AssertionError("override must be authoritative")),
    )
    monkeypatch.setenv("CONDA_OVERRIDE_GPU_MEM", "inf")

    assert gpu_mem.detect_vram_gib() is None

    monkeypatch.setenv("CONDA_OVERRIDE_GPU_MEM", "-1")

    assert gpu_mem.detect_vram_gib() is None


def test_run_dispatch_requires_declared_task_and_engine_pair(tmp_path):
    for engine in ("llamacpp-engine", "whispercpp-engine"):
        source = ROOT / "recipes" / engine / "conda-model-engine.json"
        target = tmp_path / "share" / "conda-model" / "engines" / engine / source.name
        target.parent.mkdir(parents=True)
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    prefix = str(tmp_path)
    assert (
        dispatch._run_handler_for(
            {"task": "speech-to-text", "engine": "llamacpp-engine"}, prefix
        )
        is None
    )
    assert (
        dispatch._run_handler_for(
            {"task": "image-text-to-text", "engine": "whispercpp-engine"}, prefix
        )
        is None
    )
    assert (
        dispatch._run_handler_for(
            {"task": "speech-to-text", "engine": "whispercpp-engine"}, prefix
        )
        is dispatch._run_whispercpp
    )
    assert (
        dispatch._run_handler_for(
            {"task": "image-text-to-text", "engine": "llamacpp-engine"}, prefix
        )
        is dispatch._run_llamacpp_mtmd
    )


def test_plugin_rejects_non_text_serve_before_materialization(monkeypatch):
    pointer = {"task": "image-text-to-text", "engine": "llamacpp-engine"}
    monkeypatch.setattr(
        subcommand, "_load_pointers", lambda prefix: {"vision": pointer}
    )
    monkeypatch.setattr(
        subcommand,
        "_ensure_weights",
        lambda pointer: (_ for _ in ()).throw(AssertionError("must not materialize")),
    )

    assert subcommand._cmd_serve("/prefix", "vision", "127.0.0.1", "8080", None) == 1


def test_runtime_rejects_non_text_serve_before_materialization(monkeypatch):
    pointer = {"task": "image-text-to-text", "engine": "llamacpp-engine"}
    monkeypatch.setattr(
        cli, "_load_pointer", lambda prefix, model: ("pointer", pointer)
    )
    monkeypatch.setattr(
        cli,
        "_ensure_present",
        lambda *args: (_ for _ in ()).throw(AssertionError("must not materialize")),
    )

    assert cli._cmd_serve("/prefix", "vision", "127.0.0.1", "8080", None, []) == 1


def test_plugin_chat_on_a_run_only_adapter_points_at_run(monkeypatch, capsys, tmp_path):
    install_descriptor(tmp_path, adapter_descriptor("text-generation"))
    pointer = {"model_id": "m", "task": "text-generation", "engine": ADAPTER_ENGINE}
    monkeypatch.setattr(
        subcommand,
        "_load_pointers",
        lambda prefix: {"m": dict(pointer, _pointer_path="ptr")},
    )

    assert subcommand._cmd_chat(str(tmp_path), "m") == 2
    err = capsys.readouterr().err
    assert "conda model run" in err
    assert "serve" not in err  # the engine declares no serve path


def test_runtime_text_dispatch_does_not_import_conda_or_plugin(tmp_path):
    source = ROOT / "recipes" / "llamacpp-engine" / "conda-model-engine.json"
    target = (
        tmp_path / "share" / "conda-model" / "engines" / "llamacpp-engine" / source.name
    )
    target.parent.mkdir(parents=True)
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    code = f"""
import sys
from conda_model_runtime import dispatch

handler = dispatch._run_handler_for(
    {{"task": "text-generation", "engine": "llamacpp-engine"}}, {str(tmp_path)!r}
)
assert handler is not None
assert "conda" not in sys.modules
assert "conda_model_plugin" not in sys.modules
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "runtime")

    subprocess.run([sys.executable, "-S", "-c", code], check=True, env=env)


def test_engine_resolver_supports_windows_conda_layout(tmp_path, monkeypatch):
    executable = tmp_path / "Library" / "bin" / "llama-cli.exe"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"")

    with monkeypatch.context() as patch:
        patch.setattr(dispatch.os, "name", "nt")
        assert dispatch._executable(str(tmp_path), "llama-cli") == str(executable)


def test_runtime_help_is_a_successful_console_command(capsys):
    assert cli.main(["--help"]) == 0
    output = capsys.readouterr().out
    assert "usage: cm" in output
    assert "usage: conda-model" not in output
    for verb in ("fetch", "run", "decide", "chat", "serve", "gc"):
        assert f"cm {verb}" in output


def test_runtime_exposes_only_cm_as_a_console_script():
    scripts = {
        entry.name
        for entry in distribution("conda-model-runtime").entry_points
        if entry.group == "console_scripts"
    }

    assert scripts == {"cm"}


def test_runtime_usage_errors_name_cm(capsys):
    for argv, expected in (
        ([], "usage: cm"),
        (["unknown"], "cm: unknown verb"),
        (["run"], "usage: cm run"),
        (["chat"], "usage: cm chat"),
        (["serve"], "usage: cm serve"),
        (["decide"], "usage: cm decide"),
    ):
        assert cli.main(argv) == 2
        error = capsys.readouterr().err
        assert expected in error
        assert "conda-model" not in error


def test_runtime_materialization_uses_cm_progress_prefix(monkeypatch):
    calls = []

    def ensure_weights(pointer, prefix, *, progress_prefix, full_verify, **hooks):
        calls.append((pointer, prefix, progress_prefix, full_verify))
        return "/weights"

    monkeypatch.setattr(cli.ensure, "ensure_weights", ensure_weights)

    assert cli._ensure_present("/pointer.json", "/prefix", "model") == "/weights"
    assert calls == [("/pointer.json", "/prefix", "cm", False)]


def _fetch_pointer(tmp_path: Path) -> tuple[str, dict]:
    ptr_path = tmp_path / "share" / "conda-model" / "model" / "conda-model.json"
    return str(ptr_path), {
        "model_id": "model",
        "files": [{"filename": "model.gguf"}],
        "_pointer_path": str(ptr_path),
    }


def test_runtime_fetch_verifies_in_full_but_run_does_not(monkeypatch, tmp_path):
    ptr_path, pointer = _fetch_pointer(tmp_path)
    seen = []
    monkeypatch.setattr(cli, "_load_pointer", lambda prefix, model: (ptr_path, pointer))
    monkeypatch.setattr(
        cli.ensure,
        "ensure_weights",
        lambda *args, full_verify, **kwargs: seen.append(full_verify) or "/w",
    )
    monkeypatch.setattr(
        cli.dispatch, "_run_handler_for", lambda ptr, prefix: lambda *args: 0
    )

    assert cli._cmd_fetch("/prefix", ["model"]) == 0
    assert cli._cmd_run("/prefix", "model", "hi", []) == 0
    assert seen == [True, False]


def test_plugin_fetch_verifies_in_full_but_run_does_not(monkeypatch, tmp_path):
    from conda_model_runtime import ensure

    _, pointer = _fetch_pointer(tmp_path)
    pointer.update(engine="llamacpp-engine", task="text-generation")
    seen = []
    monkeypatch.setattr(subcommand, "_load_pointers", lambda prefix: {"model": pointer})
    monkeypatch.setattr(
        ensure,
        "ensure_weights",
        lambda path, *, full_verify, **kwargs: seen.append(full_verify) or "/w",
    )
    monkeypatch.setattr(
        subcommand, "_run_handler_for", lambda ptr, prefix: lambda *a: 0
    )

    assert subcommand._cmd_fetch("/prefix", ["model"]) == 0
    assert subcommand._cmd_run("/prefix", "model", text="hi") == 0
    assert seen == [True, False]


@pytest.mark.parametrize(
    ("handler", "args"),
    [
        (dispatch._run_llamacpp, ("/w", "a\x00b")),
        (dispatch._run_mlx, ("/w", "a\x00b")),
        (dispatch._run_vllm, ("/w", "a\x00b")),
        (dispatch._run_llamacpp_mtmd, ("/w", "/img.png", "a\x00b")),
    ],
    ids=["llamacpp", "mlx", "vllm", "mtmd"],
)
def test_prompt_with_nul_raises_typed_error_before_exec(monkeypatch, handler, args):
    from conda_model_runtime.exceptions import InvalidPromptError

    def no_exec(*a, **k):
        raise AssertionError("must not exec an engine with a NUL in its argv")

    monkeypatch.setattr(dispatch.subprocess, "run", no_exec)
    with pytest.raises(InvalidPromptError, match="NUL byte"):
        handler("/prefix", *args)


def test_runtime_run_reports_invalid_prompt(monkeypatch, tmp_path, capsys):
    from conda_model_runtime.exceptions import InvalidPromptError

    ptr_path, pointer = _fetch_pointer(tmp_path)
    monkeypatch.setattr(cli, "_load_pointer", lambda prefix, model: (ptr_path, pointer))
    monkeypatch.setattr(cli.ensure, "ensure_weights", lambda *a, **k: "/w")

    def handler(*args):
        raise InvalidPromptError("llama.cpp")

    monkeypatch.setattr(cli.dispatch, "_run_handler_for", lambda ptr, prefix: handler)

    assert cli._cmd_run("/prefix", "model", "hi", []) == 2
    assert "cm run: the prompt contains a NUL byte" in capsys.readouterr().err


def test_plugin_run_reports_invalid_prompt(monkeypatch, tmp_path, capsys):
    from conda_model_runtime import ensure
    from conda_model_runtime.exceptions import InvalidPromptError

    _, pointer = _fetch_pointer(tmp_path)
    pointer.update(engine="llamacpp-engine", task="text-generation")
    monkeypatch.setattr(subcommand, "_load_pointers", lambda prefix: {"model": pointer})
    monkeypatch.setattr(ensure, "ensure_weights", lambda *a, **k: "/w")

    def handler(*args):
        raise InvalidPromptError("llama.cpp")

    monkeypatch.setattr(subcommand, "_run_handler_for", lambda ptr, prefix: handler)

    assert subcommand._cmd_run("/prefix", "model", text="hi") == 2
    assert "conda model run: the prompt contains a NUL byte" in capsys.readouterr().err


def test_runtime_dispatches_supported_verbs(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_self_prefix", lambda: "/prefix")
    monkeypatch.setattr(
        cli,
        "_cmd_fetch",
        lambda prefix, models: calls.append(("fetch", prefix, models)) or 10,
    )
    monkeypatch.setattr(
        cli,
        "_cmd_run",
        lambda prefix, model, prompt, extra: (
            calls.append(("run", prefix, model, prompt, extra)) or 11
        ),
    )
    monkeypatch.setattr(
        cli,
        "_cmd_chat",
        lambda prefix, model, extra: calls.append(("chat", prefix, model, extra)) or 12,
    )
    monkeypatch.setattr(
        cli,
        "_cmd_serve",
        lambda prefix, model, host, port, api_key, extra: (
            calls.append(("serve", prefix, model, host, port, api_key, extra)) or 13
        ),
    )

    from conda_model_runtime import gc

    monkeypatch.setattr(gc, "_main", lambda argv: calls.append(("gc", argv)) or 14)

    assert cli.main(["fetch", "first", "second"]) == 10
    assert cli.main(["run", "model", "hello", "world", "--", "--temp", "0.1"]) == 11
    assert cli.main(["chat", "model", "--", "--top-k", "20"]) == 12
    assert (
        cli.main(
            [
                "serve",
                "model",
                "--host",
                "0.0.0.0",
                "--port",
                "9000",
                "--api-key",
                "secret",
                "--",
                "--parallel",
                "2",
            ]
        )
        == 13
    )
    assert cli.main(["gc", "/prefix"]) == 14
    assert calls == [
        ("fetch", "/prefix", ["first", "second"]),
        ("run", "/prefix", "model", "hello world", ["--temp", "0.1"]),
        ("chat", "/prefix", "model", ["--top-k", "20"]),
        (
            "serve",
            "/prefix",
            "model",
            "0.0.0.0",
            "9000",
            "secret",
            ["--parallel", "2"],
        ),
        ("gc", ["/prefix"]),
    ]
