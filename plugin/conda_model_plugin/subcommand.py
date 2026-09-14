"""``conda model`` subcommand -- the stateless run/introspect DX verb.

This is NOT the install/resolve subcommand that was deleted on 2026-08-01 (that one did hardware-aware
engine selection, which turned out to be expressible declaratively via multi-build packages -- see
spec/BACKLOG.md / spec/09_why_conda_model.md). This is the one piece those docs explicitly left open: a
stateless helper for *running* an already-installed model, plus two read-only introspection verbs.

  conda model search [term]              discover INSTALLABLE models in the configured channels
  conda model install <model> [flags]    sugar over `conda install`: --format/--engine/--quant globs
  conda model fetch [model ...]          prefetch weights now (CI); no args = every installed model
  conda model run   <model> [input...]   ONE-SHOT inference (needs input); dispatch on engine, hand off
  conda model chat  <model>              INTERACTIVE chat REPL (text-generation engines)
  conda model serve <model>              serve the model over an OpenAI-compatible HTTP endpoint
  conda model list                        show installed model NAMES (fixes package-vs-model confusion)
  conda model info <model>                pretty-print the conda-model.json pointer

`run` and `chat` are split on purpose so each verb does ONE thing on EVERY engine: `run` always takes
input and one-shots (prompt text, or an `--image`/`--audio` file for vision/ASR); `chat` always opens
an interactive REPL (only the text engines that have one). This replaces the earlier single `run` that
silently opened a REPL for some engines and errored for others.

`run`/`chat`/`serve` forward everything after a `--` separator VERBATIM to the engine's own binary, so
native flags work unchanged (`conda model run <m> "hi" -- --temp 0.1`, `conda model serve <m> -- -c 8192`)
-- same `--` passthrough convention as core `conda run`. This is deliberate: `conda model` adds a
name->path->dispatch convenience layer and otherwise gets out of the engine's way (we also pass the
engine's own stdout/stderr through untouched). Exception: vLLM one-shot `run` is an inline python
driver, not a CLI, so it has no flags to forward -- it prints a note and points at `serve` instead.

It reimplements no inference: `run` reads the `conda-model.json` handoff pointer the model package
ships as content, resolves the model NAME -> weights path (materializing the weights lazily on first
use via `conda_model_runtime.ensure_weights`), dispatches on the pointer's `engine`, and
`subprocess`es out to the engine's own binary (`llama-run`, owned by the real `llama.cpp` package).
That is conda's lane (orchestration: name -> path -> hand off), same as the activation hook this
replaced -- but as a base-loaded subcommand it needs no `conda activate` (killing the "reactivate
after install" quirk) and hides the engine name behind the pointer.

Install and solve remain 100% stock conda; only this convenience run verb is plugin-provided (Layer 2
`doc-summarizer` still runs on stock conda via an absolute-path `llama-run` handoff).
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from conda_model_runtime import dispatch
from conda_model_runtime.dispatch import (  # re-exported so callers/tests keep importing them here
    _ENGINE_CHAT,
    _ENGINE_RUNNERS,
    _ENGINE_SERVERS,
    _TASK_RUNNERS,
    _find_gguf_pair,
    _run_handler_for,
    _serve_handler_for,
    _strip_llama_cli_banner,
)

__all__ = (
    "_ENGINE_CHAT",
    "_ENGINE_RUNNERS",
    "_ENGINE_SERVERS",
    "_TASK_RUNNERS",
    "_find_gguf_pair",
    "_run_handler_for",
    "_serve_handler_for",
    "_strip_llama_cli_banner",
)

# The engine->argv hand-off (run/chat/serve) lives in the conda-free `conda_model_runtime.dispatch`
# so the plugin and the manager-neutral `cm` CLI share ONE implementation and cannot drift.
# Diagnostics from those handlers should name the verb the user typed on THIS side -- `conda model`.
dispatch.MSG_PREFIX = "conda model"


def _pointer_dir(ptr: dict) -> str:
    """The directory the pointer file lives in (``.../share/conda-model/<id>``), stashed by
    ``_load_pointers``. It is the base every relative weight path resolves against."""
    p = ptr.get("_pointer_path")
    return os.path.dirname(p) if p else ""


def _resolved_weights(ptr: dict) -> str:
    """Absolute weights path derived from the declarative pointer WITHOUT fetching (read-only).

    Uses the runtime package's single resolver so `list`/`info` report exactly the path `run` will
    materialize into. Returns "" for a solve/gate-only model (empty ``files``)."""
    from conda_model_runtime.ensure import resolved_weights_path

    return resolved_weights_path(ptr, _pointer_dir(ptr))


def _files_present(ptr: dict) -> bool:
    """Whether every declared path is a regular file of the expected size."""
    pointer_dir = _pointer_dir(ptr)
    for file in ptr["files"]:
        try:
            entry = os.lstat(os.path.join(pointer_dir, file["filename"]))
        except OSError:
            return False
        if not stat.S_ISREG(entry.st_mode) or entry.st_size != file["size_bytes"]:
            return False
    return True


def _ensure_weights(ptr: dict) -> str | None:
    """Return fully verified weights, or render one materialization failure."""
    from conda_model_runtime.ensure import ensure_weights
    from conda_model_runtime.exceptions import (
        ModelMaterializationError,
        PointerValidationError,
    )

    p = ptr.get("_pointer_path")
    if not p:
        _err(f"conda model: pointer path missing for '{ptr.get('model_id', '?')}'")
        return None
    try:
        return ensure_weights(p)
    except (PointerValidationError, ModelMaterializationError, OSError) as exc:
        _err(
            f"conda model: failed to materialize weights for "
            f"'{ptr.get('model_id', '?')}': {exc}"
        )
        return None


def _weights_status(ptr: dict) -> str:
    """Report solve-only, present, incomplete, or not fetched without downloading."""
    files = ptr.get("files") or []
    if not files:
        return "solve-only"
    if _files_present(ptr):
        return "present"
    pointer_dir = _pointer_dir(ptr)
    if any(
        os.path.lexists(os.path.join(pointer_dir, file["filename"])) for file in files
    ):
        return "incomplete"
    return "not fetched"


# `conda model install` is pure client-side sugar over the Phase-1 MatchSpecs: it translates
# --format/--engine/--quant into the same build-string globs branches 1-5 publish and hands them to
# stock `conda install`. It changes no repodata and resolves to the exact packages already on the
# channel. Each engine serves a fixed set of weight FORMATS (the format->engine edge the model
# packages already declare); --engine picks that group and --format narrows within it.
_ENGINE_FORMATS: dict[str, tuple[str, ...]] = {
    "llamacpp": ("gguf",),
    "mlx": ("mlx",),
    "vllm": ("safetensors", "gptq"),
}
# Accept the common spellings a user might type for an engine.
_ENGINE_ALIASES: dict[str, str] = {
    "llamacpp": "llamacpp",
    "llama.cpp": "llamacpp",
    "llamacpp-engine": "llamacpp",
    "llama-cpp": "llamacpp",
    "mlx": "mlx",
    "mlx-engine": "mlx",
    "vllm": "vllm",
    "vllm-engine": "vllm",
}


def _normalize_engine(engine: str) -> str:
    """Map an engine spelling to its canonical key, or raise ValueError for an unknown engine."""
    key = _ENGINE_ALIASES.get(engine.strip().lower())
    if key is None:
        known = ", ".join(sorted(_ENGINE_FORMATS))
        raise ValueError(f"unknown engine '{engine}' (known engines: {known})")
    return key


def _resolve_format(fmt: str | None, engine: str | None) -> str | None:
    """Reconcile --format and --engine into a single weight format (or None if neither is given).

    --engine selects the format group it serves; --format narrows within it. Giving both a format
    and an engine that cannot serve it is a contradiction (ValueError)."""
    if engine is not None:
        allowed = _ENGINE_FORMATS[_normalize_engine(engine)]
        if fmt is not None:
            if fmt not in allowed:
                raise ValueError(
                    f"--format {fmt} contradicts --engine {engine} "
                    f"(that engine serves: {', '.join(allowed)})"
                )
            return fmt
        # No explicit format: default to the engine's canonical (first) format.
        return allowed[0]
    return fmt


def _build_glob(fmt: str | None, quant_token: str | None) -> str | None:
    """The build-string glob for a (format, quant) pair, honoring the fixed {format}_{quant}_ order."""
    if fmt and quant_token:
        return f"{fmt}_{quant_token}_*"
    if fmt:
        return f"{fmt}_*"
    if quant_token:
        return f"*_{quant_token}_*"
    return None


def _install_specs(
    model: str,
    fmt: str | None = None,
    engine: str | None = None,
    quant: str | None = None,
) -> list[str]:
    """Translate a model + optional --format/--engine/--quant into MatchSpecs for `conda install`.

    No flags -> a bare `<model>` (branch-3 build numbers pick the platform default). A resolved
    format also pins the env-wide `model-format` mutex so any other model in the env agrees. The
    quant token strips underscores to match the build string (q4_k_m -> q4km)."""
    resolved_fmt = _resolve_format(fmt, engine)
    quant_token = quant.replace("_", "") if quant else None
    glob_spec = _build_glob(resolved_fmt, quant_token)
    specs = [f"{model}[build={glob_spec}]"] if glob_spec else [model]
    if resolved_fmt:
        specs.append(f"model-format=*={resolved_fmt}")
    return specs


def _cmd_install(
    prefix: str,
    model: str,
    fmt: str | None,
    engine: str | None,
    quant: str | None,
    channels: list[str] | None = None,
    override_channels: bool = False,
    yes: bool = False,
    dry_run: bool = False,
    extra: list[str] | None = None,
) -> int:
    """Resolve the sugar flags to MatchSpecs and shell to stock `conda install` in the target env."""
    extra = extra or []
    try:
        specs = _install_specs(model, fmt, engine, quant)
    except ValueError as exc:
        _err(f"conda model install: {exc}")
        return 2
    conda = shutil.which("conda")
    command = (
        [conda, "install"] if conda else [sys.executable, "-m", "conda", "install"]
    )
    command += ["-p", prefix]
    for channel in channels or []:
        command += ["-c", channel]
    if override_channels:
        command.append("--override-channels")
    if yes:
        command.append("-y")
    if dry_run:
        command.append("--dry-run")
    # All optionals (first-class flags + any post-`--` passthrough) go BEFORE the model specs so
    # conda's single nargs="*" package positional stays contiguous -- argparse cannot split it
    # across optionals.
    command += [*extra, *specs]
    return subprocess.call(command)


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Add the search/install/run/chat/serve/list/info sub-verbs. Each takes conda-standard -n/-p."""
    sub = parser.add_subparsers(
        dest="cmd", metavar="{search,install,fetch,run,chat,serve,list,info}"
    )

    def _add_target(p: argparse.ArgumentParser) -> None:
        # dest `name`/`prefix` so conda's determine_target_prefix() picks them up unchanged.
        p.add_argument("-n", "--name", metavar="ENV", help="target environment by name")
        p.add_argument(
            "-p", "--prefix", metavar="PATH", help="target environment by full path"
        )

    p_search = sub.add_parser(
        "search", help="discover installable models in the configured channels"
    )
    p_search.add_argument(
        "term",
        nargs="?",
        default=None,
        help="filter by substring of the package name / engine (optional)",
    )
    p_search.add_argument(
        "-c",
        "--channel",
        action="append",
        dest="channels",
        metavar="CHANNEL",
        help="search this channel (repeatable); defaults to your configured channels",
    )
    p_search.add_argument(
        "--platform",
        dest="platform",
        default=None,
        metavar="SUBDIR",
        help="search this platform subdir instead of the host's (e.g. linux-64)",
    )

    p_install = sub.add_parser(
        "install",
        help="install a model, translating --format/--engine/--quant to a build-string MatchSpec",
        epilog="Pure sugar over stock `conda install`: `conda model install qwen2.5-0.5b "
        "--format gguf --quant q8_0 -c ./channel` resolves to "
        "`qwen2.5-0.5b[build=gguf_q80_*]`. No selection flags installs the platform default. "
        "The common conda-install flags (-c, --override-channels, -y, --dry-run) are first-class "
        "and forwarded; anything after a `--` is also forwarded verbatim for the long tail.",
    )
    _add_target(p_install)
    p_install.add_argument("model", help="model name (see `conda model search`)")
    p_install.add_argument(
        "--format",
        dest="format",
        default=None,
        metavar="FORMAT",
        help="weight format to select (e.g. gguf, mlx, safetensors)",
    )
    p_install.add_argument(
        "--engine",
        dest="engine",
        default=None,
        metavar="ENGINE",
        help="engine to target (llamacpp, mlx, vllm); selects that engine's format group",
    )
    p_install.add_argument(
        "--quant",
        dest="quant",
        default=None,
        metavar="QUANT",
        help="quantization to select (e.g. q4_k_m, q8_0, 4bit)",
    )
    # First-class conda-install flags so channels/confirmation don't have to ride the `--` tail.
    p_install.add_argument(
        "-c",
        "--channel",
        action="append",
        dest="channels",
        metavar="CHANNEL",
        help="channel to search (repeatable); forwarded to conda install",
    )
    p_install.add_argument(
        "--override-channels",
        action="store_true",
        dest="override_channels",
        help="do not search default/.condarc channels (forwarded to conda install)",
    )
    p_install.add_argument(
        "-y",
        "--yes",
        action="store_true",
        dest="yes",
        help="do not ask for confirmation (forwarded to conda install)",
    )
    p_install.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="only display what would be done (forwarded to conda install)",
    )
    # Absorb any remaining post-`--` tokens so conda's strict parser does not reject them (same trick
    # as `run`'s nargs="*" prompt); the real passthrough slice is recovered from argv by
    # _split_passthrough and forwarded verbatim to `conda install` for flags without a first-class arg.
    p_install.add_argument("_passthrough", nargs="*", help=argparse.SUPPRESS)

    p_run = sub.add_parser(
        "run",
        help="run an installed model ONE-SHOT (needs input; see `conda model chat` "
        "for interactive)",
        epilog="Anything after a `--` is passed verbatim to the engine's own binary "
        '(e.g. `conda model run qwen2.5-0.5b "hi" -- --temp 0.1`). vLLM '
        "one-shot has no CLI, so its passthrough is ignored with a note.",
    )
    _add_target(p_run)
    p_run.add_argument("model", help="model name (see `conda model list`)")
    p_run.add_argument(
        "--image",
        metavar="FILE",
        default=None,
        help="image file for a vision (image-text-to-text) model",
    )
    p_run.add_argument(
        "--audio",
        metavar="FILE",
        default=None,
        help="audio file for a speech-to-text model (wav/mp3/flac ...)",
    )
    # NB: no `-p` short flag -- it is taken by the -p/--prefix env selector above.
    p_run.add_argument(
        "--prompt",
        dest="prompt_opt",
        metavar="TEXT",
        default=None,
        help="prompt text (alternative to the positional prompt)",
    )
    # nargs="*" (not REMAINDER) so --image/--audio are parsed as flags rather than swallowed into the
    # prompt. A prompt token that starts with '-' can be passed via --prompt or after a `--` separator.
    p_run.add_argument(
        "prompt",
        nargs="*",
        help="prompt text for text-generation, or the prompt that accompanies "
        "--image for a vision model",
    )

    p_chat = sub.add_parser(
        "chat",
        help="interactive chat REPL with an installed text-generation model",
        epilog="Anything after a `--` is passed verbatim to the engine's REPL "
        "binary (e.g. `conda model chat qwen2.5-0.5b -- --top-k 20`).",
    )
    _add_target(p_chat)
    p_chat.add_argument("model", help="model name (see `conda model list`)")

    p_serve = sub.add_parser(
        "serve",
        help="serve an installed model over an OpenAI-compatible HTTP endpoint",
        epilog="Anything after a `--` is passed verbatim to the engine's server "
        "binary (e.g. `conda model serve qwen2.5-0.5b -- -c 8192 --parallel 4`).",
    )
    _add_target(p_serve)
    p_serve.add_argument("model", help="model name (see `conda model list`)")
    p_serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to bind (default: 127.0.0.1; use 0.0.0.0 to expose on the network)",
    )
    p_serve.add_argument(
        "--port", default="8080", help="port to listen on (default: 8080)"
    )
    p_serve.add_argument(
        "--api-key",
        default=None,
        help="require this API key (llama.cpp only; MLX's server has no auth flag)",
    )

    p_fetch = sub.add_parser(
        "fetch",
        help="prefetch model weights now (e.g. in CI) instead of lazily on first run",
        epilog="With no model names, prefetches every installed model. Exits non-zero "
        "if any weights could not be fetched, so a CI step fails loudly.",
    )
    _add_target(p_fetch)
    p_fetch.add_argument(
        "models",
        nargs="*",
        help="model name(s) to prefetch (default: all installed; see `conda model list`)",
    )

    p_list = sub.add_parser(
        "list", help="list installed models in the target environment"
    )
    _add_target(p_list)

    p_info = sub.add_parser(
        "info", help="show the conda-model.json pointer for a model"
    )
    _add_target(p_info)
    p_info.add_argument("model", help="model name (see `conda model list`)")


def _target_prefix(args: argparse.Namespace) -> str:
    """Resolve -n/-p/active-env to a prefix using conda's own logic (matches the rest of conda)."""
    from conda.base.context import context, determine_target_prefix

    return str(determine_target_prefix(context, args))


def _load_pointers(prefix: str) -> dict[str, dict]:
    """Return {model_id: pointer_dict} for every conda-model.json under the env's share dir."""
    from conda_model_runtime.ensure import load_pointer

    base = Path(prefix) / "share" / "conda-model"
    out: dict[str, dict] = {}
    for path in sorted(glob.glob(str(base / "*" / "conda-model.json"))):
        try:
            ptr = load_pointer(path)
        except (OSError, ValueError):
            continue
        # The on-disk directory is the lookup key, so a mismatched pointer is not installed safely.
        mid = Path(path).parent.name
        if mid != ptr["model_id"]:
            continue
        # Stash the pointer's own path so the weights resolver (conda_model_runtime) can derive the
        # env-relative weight paths from it -- the pointer no longer carries an absolute weights_path.
        ptr["_pointer_path"] = path
        out[mid] = ptr
    return out


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _cmd_search(
    term: str | None, channels: list[str] | None, platform: str | None
) -> int:
    """Discover installable models in the channels (repodata-based; channel-agnostic). See search.py."""
    from . import search

    return search.search(term, channels, platform)


def _cmd_list(prefix: str) -> int:
    pointers = _load_pointers(prefix)
    if not pointers:
        _err(f"conda model: no models installed in {prefix}")
        _err("  discover installable models:  conda model search")
        _err("  then install one, e.g.:       conda install -c <channel> qwen2.5-0.5b")
        return 0
    rows = [("MODEL", "FORMAT", "ENGINE", "TASK", "WEIGHTS")]
    for mid, ptr in pointers.items():
        fmt = " ".join(x for x in (ptr.get("format"), ptr.get("quant")) if x) or "?"
        rows.append(
            (
                mid,
                fmt,
                ptr.get("engine", "?"),
                ptr.get("task", "text-generation"),
                _weights_status(ptr),
            )
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(r)).rstrip())
    return 0


def _resolve_model(model: str, pointers: dict[str, dict]) -> dict | None:
    """Find the pointer for `model`, printing a helpful miss message.

    The package name IS the bare model id now (`qwen2.5-0.5b`) -- format lives in the build string,
    not the name -- so the old `-gguf`/`-onnx`/`-mlx` "did you mean" suffix hint is no longer needed;
    a stale `qwen2.5-0.5b-gguf` still misses cleanly with the installed-models list below."""
    if model in pointers:
        return pointers[model]
    _err(f"conda model: no installed model named '{model}'")
    if pointers:
        _err("  installed models: " + ", ".join(sorted(pointers)))
    else:
        _err("  no models are installed in this environment (see `conda model list`)")
    return None


def _cmd_info(prefix: str, model: str) -> int:
    ptr = _resolve_model(model, _load_pointers(prefix))
    if ptr is None:
        return 1
    # The primary source url/sha now live in files[] (the unified pointer). Show the primary file's,
    # matching what `run` will fetch; a solve/gate-only model has an empty files[] -> those rows drop.
    files = ptr.get("files") or []
    primary = files[0] if files else {}
    fields = [
        ("model_id", ptr.get("model_id", model)),
        ("format", " ".join(x for x in (ptr.get("format"), ptr.get("quant")) if x)),
        ("engine", ptr.get("engine")),
        ("task", ptr.get("task", "text-generation")),
        ("weights_path", _resolved_weights(ptr)),
        ("weights", _weights_status(ptr)),
        ("source_url", primary.get("source_url")),
        ("source_revision", ptr.get("source_revision")),
        ("source_sha256", primary.get("source_sha256")),
        ("license", ptr.get("license")),
    ]
    width = max(len(k) for k, _ in fields)
    for key, val in fields:
        if val:
            print(f"  {key.ljust(width)} : {val}")
    return 0


def _cmd_fetch(prefix: str, models: list[str]) -> int:
    """Prefetch weights NOW instead of lazily on first run -- the CI / warm-the-cache verb.

    `run`/`chat`/`serve` materialize weights on first use, which is wrong for CI: it puts a multi-GB
    download on the critical path of the first request and hides a broken/offline fetch until then.
    `fetch` moves that download into an explicit, cache-able step (e.g. a CI stage that populates the
    shared cache before tests). With no model names it prefetches every installed model. Returns
    non-zero if ANY named/installed model's weights could not be made present, so a CI step fails
    loudly rather than deferring the failure to run time. Uses the SAME check-first `_ensure_weights`
    the run path uses, so it is a no-op for already-present weights and for gate/solve-only models."""
    pointers = _load_pointers(prefix)
    if models:
        targets = {}
        missing = False
        for m in models:
            ptr = _resolve_model(m, pointers)
            if ptr is None:
                missing = True
            else:
                targets[m] = ptr
        if missing:
            return 1
    else:
        targets = pointers
    if not targets:
        _err(f"conda model: no models installed in {prefix}")
        _err("  install one first, e.g.:  conda install -c <channel> qwen2.5-0.5b")
        return 0
    failed = 0
    for mid, ptr in targets.items():
        if not (ptr.get("files") or []):
            print(f"conda model: {mid} is gate/solve-only — no weights to fetch")
            continue
        weights = _ensure_weights(ptr)
        if weights is not None:
            print(f"conda model: {mid} weights present — {weights}")
        else:
            failed += 1
    return 1 if failed else 0


def _cmd_run(
    prefix: str,
    model: str,
    text: str = "",
    image: str | None = None,
    audio: str | None = None,
    extra: list[str] | None = None,
) -> int:
    """ONE-SHOT run. Always needs input; the KIND of input is fixed by the model's task:
    text-generation -> prompt text; image-text-to-text -> --image (+ optional prompt); speech-to-text
    -> --audio. No-input is a consistent, task-tailored usage error that names `conda model chat` --
    interactive mode lives there now, so `run` means exactly one thing on every engine.

    `extra` is the verbatim list of tokens the user placed after `--` (see `_split_passthrough`); it is
    forwarded to the engine's own binary so native flags (`--temp`, `-c`, `-ngl`, ...) work unchanged."""
    extra = extra or []
    ptr = _resolve_model(model, _load_pointers(prefix))
    if ptr is None:
        return 1

    # Dispatch FIRST (on task, or engine for text-gen). A solve/gate-only model (onnx) has no run path
    # here regardless of whether weights exist -- so its honest "not wired" message must win over a
    # "weights missing" complaint (those models intentionally fetch no weights). Only models we CAN run
    # reach the weights-present check below.
    engine = ptr.get("engine", "")
    task = ptr.get("task", "text-generation")
    handler = _run_handler_for(ptr)
    if handler is None:
        _err(
            f"conda model: '{model}' ({task} on '{engine}') is solve/gate-only in this POC."
        )
        _err(
            "  Running is wired for: text-generation (llama.cpp GGUF all platforms, MLX on Apple,"
        )
        _err(
            "  vLLM on a CUDA box), speech-to-text (whisper.cpp), and image-text-to-text (llama.cpp"
        )
        _err(
            "  vision). onnx installs and gates on hardware but ships no run path here; the pointer's"
        )
        _err("  engine/task fields mean adding one later is a localized change.")
        _err("  (The install succeeded -- see `conda model info " + model + "`.)")
        return 1

    # Validate the task-appropriate input BEFORE the weights check so the usage guidance (what kind of
    # input this model wants, and that chat exists) is what the user sees first.
    if task == "speech-to-text":
        if not audio:
            _err(
                f"conda model run: '{model}' is a speech-to-text model -- it needs an audio file."
            )
            _err(f"  usage:  conda model run {model} --audio <file.wav|mp3|flac ...>")
            return 2
    elif task == "image-text-to-text":
        if not image:
            _err(
                f"conda model run: '{model}' is a vision model -- it needs an image (run is one-shot)."
            )
            _err(f'  usage:  conda model run {model} --image <file> ["prompt"]')
            return 2
    else:  # text-generation
        if not text:
            _err(f"conda model run: '{model}' needs input (run is one-shot).")
            _err(f'  text:   conda model run {model} "your prompt"')
            _err(f"  chat:   conda model chat {model}          (interactive session)")
            _err(f"  serve:  conda model serve {model}         (HTTP endpoint)")
            return 2

    # Weights fetch LAZILY on first run: the pointer ships as package content, the weights do not.
    # ensure_weights is check-first (no-op once present / if a PM fetched them natively) and shows a
    # live progress bar on a real download; it returns the resolved absolute path.
    weights = _ensure_weights(ptr)
    if not weights:
        if weights is not None:
            _err(f"conda model: model '{model}' declares no runnable weights")
        return 1

    if task == "speech-to-text":
        return handler(prefix, weights, audio, extra)
    if task == "image-text-to-text":
        return handler(prefix, weights, image, text, extra)
    return handler(prefix, weights, text, extra)


def _cmd_chat(prefix: str, model: str, extra: list[str] | None = None) -> int:
    """INTERACTIVE chat REPL. Only text-generation engines with a native REPL (llama.cpp, MLX) have
    one; vLLM and the non-text tasks (ASR, vision) get an honest redirect to `run`/`serve` instead of
    the silent divergence the old dual-mode `run` produced.

    `extra` is the verbatim post-`--` token list, forwarded to the engine's REPL binary."""
    extra = extra or []
    ptr = _resolve_model(model, _load_pointers(prefix))
    if ptr is None:
        return 1

    engine = ptr.get("engine", "")
    task = ptr.get("task", "text-generation")
    if task != "text-generation":
        kind = "speech-to-text" if task == "speech-to-text" else "vision"
        flag = "--audio" if task == "speech-to-text" else "--image"
        _err(f"conda model chat: '{model}' is a {kind} model -- there's no chat mode.")
        _err(f"  usage:  conda model run {model} {flag} <file>")
        return 2

    handler = _ENGINE_CHAT.get(engine)
    if handler is None:
        _err(f"conda model chat: the '{engine}' engine has no interactive REPL.")
        _err(f'  one-shot:  conda model run   {model} "your prompt"')
        _err(f"  endpoint:  conda model serve {model}     (then use any OpenAI client)")
        return 2

    weights = _ensure_weights(ptr)  # lazy, check-first materialization on first use
    if not weights:
        if weights is not None:
            _err(f"conda model: model '{model}' declares no runnable weights")
        return 1

    return handler(prefix, weights, extra)


def _cmd_serve(
    prefix: str,
    model: str,
    host: str,
    port: str,
    api_key: str | None,
    extra: list[str] | None = None,
) -> int:
    """Start the resolved engine's OpenAI-compatible HTTP server for `model`, in the foreground.

    Same resolve->dispatch->hand-off shape as `run`, but the target binary is the engine's own
    server (`llama-server` / `mlx_lm.server`) instead of its one-shot generate CLI. This crosses the
    former "no inference-server lifecycle" scope line on purpose (see spec/09_why_conda_model.md): the
    endpoint is the standard way to wire a local model into an app/SDK, and both engines already ship
    the server, so it stays a thin hand-off -- we run it in the foreground (Ctrl-C stops it) and
    manage no daemon or persistent state ourselves.

    `extra` is the verbatim post-`--` token list, forwarded to the engine's server binary (e.g.
    `-c 8192`, `--parallel 4` for llama-server)."""
    extra = extra or []
    ptr = _resolve_model(model, _load_pointers(prefix))
    if ptr is None:
        return 1

    task = ptr.get("task", "text-generation")
    engine = ptr.get("engine", "")
    handler = _serve_handler_for(ptr)
    if handler is None:
        _err(
            f"conda model: '{model}' ({task} on '{engine}') has no serve path in this POC."
        )
        _err(
            "  Serving is text-generation only and is wired for llama.cpp, MLX, and vLLM."
        )
        _err("  (The install succeeded -- see `conda model info " + model + "`.)")
        return 1

    weights = _ensure_weights(ptr)  # lazy, check-first materialization on first use
    if not weights:
        if weights is not None:
            _err(f"conda model: model '{model}' declares no runnable weights")
        return 1

    return handler(prefix, weights, host, port, api_key, extra)


def _split_passthrough() -> list[str]:
    """Tokens after the FIRST standalone ``--`` in argv -> forwarded verbatim to the engine binary.

    conda parses with its own top-level parser but leaves ``sys.argv`` intact (conda/cli/main.py uses
    ``sys.argv[1:]``), and argparse folds everything after a standalone ``--`` into our ``nargs="*"``
    prompt rather than erroring -- but that merge LOSES the ``--`` boundary in the parsed Namespace.
    So we recover the passthrough slice from the raw argv here. `run` trims this same tail back off the
    parsed prompt (the two agree: the post-`--` tokens are exactly the prompt's suffix)."""
    raw = sys.argv[1:]
    if "--" in raw:
        return raw[raw.index("--") + 1 :]
    return []


def execute(args: argparse.Namespace) -> int:
    if not getattr(args, "cmd", None):
        _err(
            "usage: conda model {search,install,fetch,run,chat,serve,list,info} ...  "
            "(try `conda model search`)"
        )
        return 2
    # search hits the channels, not an installed env -> it must NOT resolve a target prefix.
    if args.cmd == "search":
        return _cmd_search(
            args.term, getattr(args, "channels", None), getattr(args, "platform", None)
        )
    prefix = _target_prefix(args)
    if args.cmd == "install":
        return _cmd_install(
            prefix,
            args.model,
            getattr(args, "format", None),
            getattr(args, "engine", None),
            getattr(args, "quant", None),
            channels=getattr(args, "channels", None),
            override_channels=getattr(args, "override_channels", False),
            yes=getattr(args, "yes", False),
            dry_run=getattr(args, "dry_run", False),
            extra=_split_passthrough(),
        )
    if args.cmd == "fetch":
        return _cmd_fetch(prefix, list(getattr(args, "models", []) or []))
    if args.cmd == "list":
        return _cmd_list(prefix)
    if args.cmd == "info":
        return _cmd_info(prefix, args.model)
    if args.cmd == "run":
        extra = _split_passthrough()
        # argparse folded the post-`--` tokens onto the tail of the positional prompt; strip them back
        # off so the real prompt is just the user's text (and `--` flags go only to the engine binary).
        pt = list(args.prompt or [])
        if extra:
            pt = pt[: len(pt) - len(extra)]
        text = args.prompt_opt if getattr(args, "prompt_opt", None) else " ".join(pt)
        return _cmd_run(
            prefix,
            args.model,
            text=text,
            image=args.image,
            audio=args.audio,
            extra=extra,
        )
    if args.cmd == "chat":
        return _cmd_chat(prefix, args.model, extra=_split_passthrough())
    if args.cmd == "serve":
        return _cmd_serve(
            prefix,
            args.model,
            args.host,
            args.port,
            args.api_key,
            extra=_split_passthrough(),
        )
    _err(f"conda model: unknown subcommand {args.cmd!r}")
    return 2
