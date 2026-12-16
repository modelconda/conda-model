"""Translate model selection options and delegate installation to conda."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

from conda.base.context import context, determine_target_prefix
from conda.common.constants import NULL
from conda.exceptions import ArgumentError

if TYPE_CHECKING:
    import argparse

_ENGINE_FORMATS: dict[str, tuple[str, ...]] = {
    "llamacpp": ("gguf",),
    "mlx": ("mlx",),
    "vllm": ("gptq",),
    "onnx": ("onnx",),
    "whispercpp": ("ggml",),
    "airllm": ("safetensors",),
    "laya": ("laya",),
    "diffusers": ("diffusers",),
}
_ENGINE_ALIASES: dict[str, str] = {
    "llamacpp": "llamacpp",
    "llama.cpp": "llamacpp",
    "llamacpp-engine": "llamacpp",
    "llama-cpp": "llamacpp",
    "mlx": "mlx",
    "mlx-engine": "mlx",
    "vllm": "vllm",
    "vllm-engine": "vllm",
    "onnx": "onnx",
    "onnx-engine": "onnx",
    "whispercpp": "whispercpp",
    "whisper.cpp": "whispercpp",
    "whisper-cpp": "whispercpp",
    "whispercpp-engine": "whispercpp",
    "airllm": "airllm",
    "airllm-engine": "airllm",
    "laya": "laya",
    "laya-engine": "laya",
    "diffusers": "diffusers",
    "diffusers-engine": "diffusers",
}


def _resolve_format(fmt: str | None, engine: str | None) -> str | None:
    if fmt is not None:
        fmt = fmt.strip().lower()
        if not fmt:
            raise ArgumentError("--format must not be empty")
    if engine is None:
        return fmt
    key = _ENGINE_ALIASES.get(engine.strip().lower())
    if key is None:
        known = ", ".join(sorted(_ENGINE_FORMATS))
        raise ArgumentError(f"unknown engine '{engine}' (known engines: {known})")
    allowed = _ENGINE_FORMATS[key]
    if fmt is not None and fmt not in allowed:
        raise ArgumentError(
            f"--format {fmt} contradicts --engine {engine} "
            f"(that engine serves: {', '.join(allowed)})"
        )
    return fmt or allowed[0]


def _install_specs(
    model: str,
    fmt: str | None = None,
    engine: str | None = None,
    quant: str | None = None,
) -> list[str]:
    """Select a build and pin the shared format when explicitly requested."""
    resolved_fmt = _resolve_format(fmt, engine)
    quant_token = quant.lower().replace("_", "") if quant else None
    if resolved_fmt and quant_token:
        build = f"{resolved_fmt}_{quant_token}_*"
    elif resolved_fmt:
        build = f"{resolved_fmt}_*"
    elif quant_token:
        build = f"*_{quant_token}_*"
    else:
        build = None
    specs = [f"{model}[build={build}]"] if build else [model]
    if resolved_fmt:
        specs.append(f"model-format=*={resolved_fmt}*")
    return specs


def execute(args: argparse.Namespace) -> int:
    """Run the current conda installation with parsed options and model specs."""
    specs = _install_specs(args.model, args.format, args.engine, args.quant)
    prefix = str(determine_target_prefix(context, args))
    command = [sys.executable, "-m", "conda", "install", "--prefix", prefix]
    for name, option in (
        ("channel", "--channel"),
        ("repodata_fns", "--repodata-fn"),
        ("experimental", "--experimental"),
    ):
        for value in getattr(args, name, None) or ():
            command.extend((option, value))
    for name, option in (
        ("override_channels", "--override-channels"),
        ("no_lock", "--no-lock"),
    ):
        if getattr(args, name, False):
            command.append(option)

    # The pre-parser and condarc can supply output settings outside this subparser.
    for name, context_name, option in (
        ("json", "json", "--json"),
        ("dry_run", "dry_run", "--dry-run"),
        ("yes", "always_yes", "--yes"),
        ("quiet", "quiet", "--quiet"),
        ("debug", "debug", "--debug"),
        ("trace", "trace", "--trace"),
        ("offline", "offline", "--offline"),
        ("use_index_cache", "use_index_cache", "--use-index-cache"),
        ("use_local", "use_local", "--use-local"),
    ):
        if getattr(args, name, NULL) or getattr(context, context_name):
            command.append(option)
    verbosity = args.verbosity if args.verbosity is not NULL else context.verbosity
    command.extend(["--verbose"] * verbosity)
    for name in ("console", "solver"):
        value = getattr(args, name, NULL)
        if value is NULL:
            value = getattr(context, name)
        if value:
            command.extend((f"--{name}", value))
    ssl_verify = args.ssl_verify
    if ssl_verify is NULL:
        ssl_verify = context.ssl_verify
    if ssl_verify is False:
        command.append("--insecure")
    for name in ("repodata_use_zst", "repodata_use_shards"):
        value = getattr(args, name, NULL)
        if value is not NULL:
            option = name.replace("_", "-")
            command.append(f"--{option}" if value else f"--no-{option}")
    command.extend(specs)
    return subprocess.call(command)
