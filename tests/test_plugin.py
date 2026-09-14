import builtins
import os
import subprocess
import sys
from importlib.metadata import distribution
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


def test_install_specs_bare_model_has_no_build_glob():
    # No flags -> a bare spec so branch-3 build numbers pick the platform default.
    assert subcommand._install_specs("qwen2.5-0.5b") == ["qwen2.5-0.5b"]


def test_install_specs_format_pins_build_glob_and_mutex():
    assert subcommand._install_specs("qwen2.5-0.5b", fmt="gguf") == [
        "qwen2.5-0.5b[build=gguf_*]",
        "model-format=*=gguf",
    ]


def test_install_specs_format_and_quant_strip_underscores():
    # q4_k_m -> q4km in the build string; the fixed {format}_{quant}_ order is honored.
    assert subcommand._install_specs("qwen2.5-0.5b", fmt="gguf", quant="q4_k_m") == [
        "qwen2.5-0.5b[build=gguf_q4km_*]",
        "model-format=*=gguf",
    ]


def test_install_specs_quant_only_globs_any_format():
    assert subcommand._install_specs("qwen2.5-0.5b", quant="q8_0") == [
        "qwen2.5-0.5b[build=*_q80_*]"
    ]


def test_install_specs_engine_selects_canonical_format():
    assert subcommand._install_specs("qwen2.5-0.5b", engine="llamacpp") == [
        "qwen2.5-0.5b[build=gguf_*]",
        "model-format=*=gguf",
    ]
    assert subcommand._install_specs("qwen2.5-0.5b", engine="mlx") == [
        "qwen2.5-0.5b[build=mlx_*]",
        "model-format=*=mlx",
    ]
    # vLLM serves safetensors/gptq; its canonical (first) format is safetensors.
    assert subcommand._install_specs("qwen2.5-7b", engine="vllm") == [
        "qwen2.5-7b[build=safetensors_*]",
        "model-format=*=safetensors",
    ]


def test_install_specs_engine_and_compatible_format_narrows_within_group():
    assert subcommand._install_specs("qwen2.5-7b", fmt="gptq", engine="vllm") == [
        "qwen2.5-7b[build=gptq_*]",
        "model-format=*=gptq",
    ]


def test_install_specs_engine_accepts_common_spellings():
    assert subcommand._install_specs("qwen2.5-0.5b", engine="llama.cpp") == [
        "qwen2.5-0.5b[build=gguf_*]",
        "model-format=*=gguf",
    ]
    assert subcommand._install_specs("qwen2.5-0.5b", engine="mlx-engine") == [
        "qwen2.5-0.5b[build=mlx_*]",
        "model-format=*=mlx",
    ]


def test_install_specs_contradictory_format_and_engine_raise():
    import pytest

    with pytest.raises(ValueError, match="contradicts"):
        subcommand._install_specs("qwen2.5-0.5b", fmt="mlx", engine="llamacpp")


def test_install_specs_unknown_engine_raises():
    import pytest

    with pytest.raises(ValueError, match="unknown engine"):
        subcommand._install_specs("qwen2.5-0.5b", engine="tensorrt")


def test_cmd_install_reports_contradiction_without_solving(monkeypatch):
    # A contradiction must fail fast with exit 2 and never shell out to conda.
    monkeypatch.setattr(
        subcommand.subprocess,
        "call",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not solve")),
    )
    assert (
        subcommand._cmd_install("/prefix", "qwen2.5-0.5b", "mlx", "llamacpp", None) == 2
    )


def test_cmd_install_shells_stock_conda_install_with_specs(monkeypatch):
    captured = {}

    def _fake_call(command):
        captured["command"] = command
        return 0

    monkeypatch.setattr(subcommand.subprocess, "call", _fake_call)
    monkeypatch.setattr(subcommand.shutil, "which", lambda name: "/usr/bin/conda")

    rc = subcommand._cmd_install(
        "/envs/ml", "qwen2.5-0.5b", "gguf", None, "q8_0", extra=["-y"]
    )
    assert rc == 0
    # Passthrough precedes the specs so conda's package positional stays contiguous.
    assert captured["command"] == [
        "/usr/bin/conda",
        "install",
        "-p",
        "/envs/ml",
        "-y",
        "qwen2.5-0.5b[build=gguf_q80_*]",
        "model-format=*=gguf",
    ]


def test_cmd_install_forwards_first_class_flags(monkeypatch):
    captured = {}

    def _fake_call(command):
        captured["command"] = command
        return 0

    monkeypatch.setattr(subcommand.subprocess, "call", _fake_call)
    monkeypatch.setattr(subcommand.shutil, "which", lambda name: "/usr/bin/conda")

    rc = subcommand._cmd_install(
        "/envs/ml",
        "qwen2.5-0.5b",
        "gguf",
        None,
        None,
        channels=["./channel", "defaults"],
        override_channels=True,
        yes=True,
        dry_run=True,
    )
    assert rc == 0
    # First-class flags are emitted (channels repeated, then the store_true flags), all BEFORE the
    # specs so conda's package positional stays contiguous.
    assert captured["command"] == [
        "/usr/bin/conda",
        "install",
        "-p",
        "/envs/ml",
        "-c",
        "./channel",
        "-c",
        "defaults",
        "--override-channels",
        "-y",
        "--dry-run",
        "qwen2.5-0.5b[build=gguf_*]",
        "model-format=*=gguf",
    ]


def test_cmd_install_first_class_flags_precede_passthrough_and_specs(monkeypatch):
    # Both a first-class channel and a post-`--` passthrough token land before the specs, in order.
    captured = {}

    def _fake_call(command):
        captured["command"] = command
        return 0

    monkeypatch.setattr(subcommand.subprocess, "call", _fake_call)
    monkeypatch.setattr(subcommand.shutil, "which", lambda name: "/usr/bin/conda")

    rc = subcommand._cmd_install(
        "/envs/ml",
        "qwen2.5-0.5b",
        None,
        None,
        None,
        channels=["./channel"],
        extra=["--repodata-fn", "repodata.json"],
    )
    assert rc == 0
    assert captured["command"] == [
        "/usr/bin/conda",
        "install",
        "-p",
        "/envs/ml",
        "-c",
        "./channel",
        "--repodata-fn",
        "repodata.json",
        "qwen2.5-0.5b",
    ]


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
    output = capsys.readouterr().out
    assert "usage: cm" in output
    assert "usage: conda-model" not in output
    for verb in ("fetch", "run", "chat", "serve", "gc"):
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
    ):
        assert cli.main(argv) == 2
        error = capsys.readouterr().err
        assert expected in error
        assert "conda-model" not in error


def test_runtime_materialization_uses_cm_progress_prefix(monkeypatch):
    calls = []

    def ensure_weights(pointer, prefix, *, progress_prefix):
        calls.append((pointer, prefix, progress_prefix))
        return "/weights"

    monkeypatch.setattr(cli.ensure, "ensure_weights", ensure_weights)

    assert cli._ensure_present("/pointer.json", "/prefix", "model") == "/weights"
    assert calls == [("/pointer.json", "/prefix", "cm")]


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
