import builtins
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import conda_model_plugin
from conda.plugins.types import (
    CondaPostCommand,
    CondaPostSolve,
    CondaPreTransactionAction,
    CondaSubcommand,
    CondaVirtualPackage,
)
from conda_model_plugin import gpu_mem, subcommand, vram_gate
from conda_model_runtime import cli, dispatch

ROOT = Path(__file__).resolve().parent.parent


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


def test_run_dispatch_requires_declared_task_and_engine_pair():
    assert (
        dispatch._run_handler_for(
            {"task": "speech-to-text", "engine": "llamacpp-engine"}
        )
        is None
    )
    assert (
        dispatch._run_handler_for(
            {"task": "image-text-to-text", "engine": "whispercpp-engine"}
        )
        is None
    )
    assert (
        dispatch._run_handler_for(
            {"task": "speech-to-text", "engine": "whispercpp-engine"}
        )
        is dispatch._run_whispercpp
    )
    assert (
        dispatch._run_handler_for(
            {"task": "image-text-to-text", "engine": "llamacpp-engine"}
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


def test_runtime_text_dispatch_does_not_import_conda_or_plugin():
    code = """
import sys
from conda_model_runtime import dispatch

handler = dispatch._run_handler_for(
    {"task": "text-generation", "engine": "llamacpp-engine"}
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
    assert "usage: conda-model" in capsys.readouterr().out
