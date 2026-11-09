"""Model installation, discovery, and runtime commands.

Install translates selection options and delegates to conda. Runtime commands resolve
installed model pointers and hand execution to the declared engine.
"""

from __future__ import annotations

import glob
import json
import os
import stat
import sys
from argparse import SUPPRESS
from pathlib import Path
from typing import TYPE_CHECKING

from conda_model_runtime import dispatch
from conda_model_runtime.dispatch import (
    _chat_handler_for,
    _find_gguf_pair,
    _run_handler_for,
    _strip_llama_cli_banner,
    serve_model,
)
from conda_model_runtime.engine_descriptor import (
    check_serve_auth,
    has_serve_path,
    serve_entry,
)
from conda_model_runtime.exceptions import AppError, EngineDescriptorError
from conda_model_runtime.inventory import inventory

if TYPE_CHECKING:
    import argparse

__all__ = (
    "_chat_handler_for",
    "_find_gguf_pair",
    "_run_handler_for",
    "_strip_llama_cli_banner",
    "has_serve_path",
    "serve_entry",
    "serve_model",
)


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


def _ensure_weights(ptr: dict, *, full_verify: bool = False) -> str | None:
    """Return fully verified weights, or render one materialization failure.

    A ``verifying weights`` status line shows only while a file is really hashed (a first run, or
    ``full_verify`` for ``fetch``); repeat runs skip the hash via verification stamps.
    """
    from conda_model_runtime.ensure import ensure_weights
    from conda_model_runtime.exceptions import (
        ModelMaterializationError,
        PointerValidationError,
    )
    from conda_model_runtime.progress import ensure_reporter

    model_id = ptr.get("model_id", "?")
    p = ptr.get("_pointer_path")
    if not p:
        _err(f"conda model: pointer path missing for '{model_id}'")
        return None
    line, verifying = ensure_reporter(model_id, enabled=not dispatch.verbose_enabled())

    try:
        return ensure_weights(
            p,
            progress_prefix="conda model",
            full_verify=full_verify,
            on_verify=verifying,
            before_fetch=line.clear,
        )
    except (PointerValidationError, ModelMaterializationError, OSError) as exc:
        line.clear()
        _err(f"conda model: failed to materialize weights for '{model_id}': {exc}")
        return None
    finally:
        line.clear()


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


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Add the search/install/run/chat/serve/list/info sub-verbs. Each takes conda-standard -n/-p."""
    from conda.cli.helpers import (
        add_output_and_prompt_options,
        add_parser_channels,
        add_parser_networking,
        add_parser_prefix,
        add_parser_solver,
    )
    from conda_model_runtime import decision

    sub = parser.add_subparsers(
        dest="cmd", metavar="{search,install,fetch,run,decide,chat,serve,list,info}"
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
        "`qwen2.5-0.5b[build=gguf_q80_*]` plus `model-format=*=gguf*`. "
        "--format or --engine pins the shared format. No selection flags installs the platform default. "
        "Conda channel, networking, solver, and output options are forwarded to conda install. "
        "Exactly one model is accepted. Use conda install directly for other options.",
    )
    add_parser_prefix(p_install)
    add_parser_channels(p_install)
    add_parser_networking(p_install)
    add_parser_solver(p_install)
    add_output_and_prompt_options(p_install)
    p_install.add_argument("model", help="model name (see `conda model search`)")
    p_install.add_argument(
        "--format",
        dest="format",
        default=None,
        metavar="FORMAT",
        help="weight format to select (e.g. gguf, mlx, gptq, onnx, ggml, safetensors, laya, "
        "diffusers)",
    )
    p_install.add_argument(
        "--engine",
        dest="engine",
        default=None,
        metavar="ENGINE",
        help="engine to target (llamacpp, mlx, vllm, onnx, whispercpp, airllm, laya, diffusers)",
    )
    p_install.add_argument(
        "--quant",
        dest="quant",
        default=None,
        metavar="QUANT",
        help="quantization to select (e.g. q4_k_m, q8_0, 4bit, bf16)",
    )
    p_run = sub.add_parser(
        "run",
        help="run an installed model ONE-SHOT (needs input; see `conda model chat` "
        "for interactive)",
        epilog="Anything after a `--` is passed verbatim to the engine's own binary "
        '(e.g. `conda model run qwen2.5-0.5b "hi" -- --temp 0.1`). vLLM and AirLLM '
        "one-shot have no CLI, so their passthrough is ignored with a note. A text-to-image "
        "model takes `-- --seed N --steps N --width W --height H --guidance G` "
        '(e.g. `conda model run z-image-turbo "a red fox" -o fox.png -- --seed 7`).',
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
    p_run.add_argument(
        "-o",
        "--output",
        dest="image_output",
        metavar="FILE",
        default=None,
        help="PNG to write for a text-to-image model (default: ./<model>-<UTC time>-<seed>.png)",
    )
    # Long form only: conda's own pre-parser owns `-v/--verbose` (dest `verbosity`), and a distinct
    # dest keeps ours from colliding with it in the shared namespace.
    p_run.add_argument(
        "--verbose",
        dest="model_verbose",
        action="store_true",
        help="show the engine's raw output (AirLLM: per-token progress bars) instead of "
        "the one-line progress summary",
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
        help="prompt text for text-generation or text-to-image, the prompt that accompanies "
        "--image for a vision model, or the state for a decision model",
    )
    # A decision model's `run` takes the same question flags as `decide`.
    decision.add_arguments(p_run)

    p_decide = sub.add_parser(
        "decide",
        help="ask an installed decision model typed questions about a state (one forward pass)",
        epilog='Example: `conda model decide laya-en-421m "I was charged twice" '
        "--choice department=billing,technical,shipping`. The state may be text, @file, or - "
        "for stdin; text that parses as a JSON object/array is sent as that structure. A GGUF "
        "decision model (llama.cpp) is answered by a temporary llama-server; anything after a "
        "`--` is passed to it verbatim.",
    )
    _add_target(p_decide)
    p_decide.add_argument("model", help="model name (see `conda model list`)")
    p_decide.add_argument(
        "state", nargs="*", help="the state: text (words are joined), @file, or -"
    )
    decision.add_arguments(p_decide)
    p_decide.add_argument(
        "--verbose",
        dest="model_verbose",
        action="store_true",
        help="show the engine's raw output instead of the one-line progress summary",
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
        help="serve an installed model over HTTP (OpenAI-compatible for text "
        "generation, /v1/systemone for decision models)",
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
        help="require this API key (llama.cpp, vLLM, Laya; MLX's server has no auth flag)",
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
        "list",
        help="list installed models in the target environment",
        allow_abbrev=False,
    )
    _add_target(p_list)
    p_list.add_argument(
        "--json",
        action="store_true",
        default=SUPPRESS,
        help="print the versioned installed-model inventory",
    )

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
        if Path(path).parent.name.casefold() == "engines":
            continue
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


def _cmd_list(prefix: str, *, as_json: bool = False) -> int:
    if as_json:
        try:
            result = inventory(prefix)
        except AppError as exc:
            _err(
                f"conda model list: could not read installed models in {prefix}: {exc}"
            )
            return 1
        except OSError:
            _err(
                f"conda model list: could not read installed models in {prefix}; "
                "check that the environment is accessible and you have permission to read it."
            )
            return 1
        print(json.dumps(result))
        return 0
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
        ("interface", ptr.get("interface")),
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
    the run path uses, so it downloads nothing for already-present weights and for gate/solve-only
    models -- but it re-hashes present files in full (`full_verify`), ignoring verification stamps."""
    dispatch.MSG_PREFIX = "conda model"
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
        weights = _ensure_weights(ptr, full_verify=True)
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
    args: argparse.Namespace | None = None,
    output: str | None = None,
) -> int:
    """ONE-SHOT run. Always needs input; the KIND of input is fixed by the model's task:
    text-generation -> prompt text; text-to-image -> prompt text (+ optional ``-o out.png``);
    image-text-to-text -> --image (+ optional prompt); speech-to-text -> --audio. No-input is a
    consistent, task-tailored usage error that names `conda model chat` -- interactive mode lives
    there now, so `run` means exactly one thing on every engine.

    `extra` is the verbatim list of tokens the user placed after `--` (see `_split_passthrough`); it is
    forwarded to the engine's own binary so native flags (`--temp`, `-c`, `-ngl`, ...) work unchanged."""
    dispatch.MSG_PREFIX = "conda model"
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
    try:
        handler = _run_handler_for(ptr, prefix)
    except EngineDescriptorError as exc:
        _err(f"conda model: {exc}")
        return 1
    if handler is None:
        _err(
            f"conda model: '{model}' ({task} on '{engine}') is solve/gate-only in this POC."
        )
        _err(
            "  Running is wired for: text-generation (llama.cpp GGUF all platforms, MLX on Apple,"
        )
        _err("  vLLM on a CUDA box, AirLLM safetensors), speech-to-text (whisper.cpp),")
        _err(
            "  image-text-to-text (llama.cpp vision), text-to-image (diffusers), and decision"
        )
        _err("  (laya-engine, llamacpp-engine).")
        _err(
            "  onnx installs and gates on hardware but ships no run path here; the pointer's"
        )
        _err("  engine/task fields mean adding one later is a localized change.")
        _err("  (The install succeeded -- see `conda model info " + model + "`.)")
        return 1

    # A decision model's input is a state plus typed questions, not a prompt: same flags as `decide`.
    if task == "decision":
        if args is None:
            _err(
                f"conda model run: '{model}' is a decision model -- it takes typed questions."
            )
            _err(f'  usage:  conda model decide {model} "state" --choice ID=a,b,c')
            return 2
        return _cmd_decide(prefix, model, args, text, extra)

    if output is not None and task != dispatch.TEXT_TO_IMAGE:
        _err(
            f"conda model run: -o/--output is only for text-to-image models; '{model}' is {task}."
        )
        return 2

    # Validate the task-appropriate input BEFORE the weights check so the usage guidance (what kind of
    # input this model wants, and that chat exists) is what the user sees first.
    if task == dispatch.TEXT_TO_IMAGE:
        if not text:
            _err(
                f"conda model run: '{model}' is a text-to-image model -- it needs a prompt."
            )
            _err(f'  usage:  conda model run {model} "a red fox in snow" [-o fox.png]')
            return 2
    elif task == "speech-to-text":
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

    from conda_model_runtime.exceptions import InvalidPromptError

    try:
        if task == dispatch.TEXT_TO_IMAGE:
            return handler(prefix, weights, text, output, extra)
        if task == "speech-to-text":
            return handler(prefix, weights, audio, extra)
        if task == "image-text-to-text":
            return handler(prefix, weights, image, text, extra)
        return handler(prefix, weights, text, extra)
    except InvalidPromptError as exc:
        _err(f"conda model run: {exc}")
        return 2


def _cmd_decide(
    prefix: str,
    model: str,
    args: argparse.Namespace,
    state: str,
    extra: list[str] | None = None,
) -> int:
    """ONE decision: ask a decision model the flag-defined questions about ``state``.

    Same order as `run`: resolve the handler, validate the request (no download for a typo), then
    materialize the weights and hand off."""
    from conda_model_runtime import decision, llama_server
    from conda_model_runtime.exceptions import (
        DecisionEngineArgsError,
        DecisionEngineError,
        DecisionRequestError,
        DecisionResponseError,
    )

    dispatch.MSG_PREFIX = "conda model"
    ptr = _resolve_model(model, _load_pointers(prefix))
    if ptr is None:
        return 1
    task = ptr.get("task", "text-generation")
    engine = ptr.get("engine", "")
    if task != decision.TASK:
        _err(f"conda model decide: '{model}' is a {task} model, not a decision model.")
        _err(f'  usage:  conda model run {model} "your prompt"')
        return 2
    try:
        handler = _run_handler_for(ptr, prefix)
    except EngineDescriptorError as exc:
        _err(f"conda model: {exc}")
        return 1
    if handler is None:
        _err(
            f"conda model: '{model}' (decision on '{engine}') has no decision run path here."
        )
        return 1
    try:
        request = decision.request_from_args(args, state)
        decision.check_limits(
            request,
            "systemone-server"
            if handler is dispatch._run_llamacpp_decision
            else "python",
        )
    except DecisionRequestError as exc:
        _err(f"conda model decide: {exc}")
        _err(
            f'  usage:  conda model decide {model} "state"|@file|- --choice ID=a,b,c '
            "(see `conda model decide --help`)"
        )
        return 2

    weights = _ensure_weights(ptr)  # lazy, check-first materialization on first use
    if not weights:
        if weights is not None:
            _err(f"conda model: model '{model}' declares no runnable weights")
        return 1
    as_json = bool(
        getattr(args, "decision_json", False) or getattr(args, "json", False) is True
    )
    pointer_path = ptr.get("_pointer_path") or os.path.join(
        prefix, "share", "conda-model", model, "conda-model.json"
    )
    try:
        if handler is dispatch._run_llamacpp_decision:
            try:
                llama_server.check_decision_engine_args(
                    weights, ptr.get("engine_args", [])
                )
            except DecisionEngineArgsError as exc:
                raise DecisionEngineArgsError(
                    f"{pointer_path}: {exc}",
                    pointer_path=pointer_path,
                    field=exc.field,
                ) from exc
            except DecisionEngineError as exc:
                raise DecisionEngineError(
                    f"{pointer_path}: {exc}", context={"pointer_path": pointer_path}
                ) from exc
        return handler(
            prefix,
            weights,
            request,
            [*ptr.get("engine_args", []), *(extra or [])],
            as_json=as_json,
            model=ptr.get("model_id", model),
        )
    except DecisionRequestError as exc:
        _err(f"conda model decide: {exc}")
        return 2
    except DecisionEngineError as exc:
        _err(f"conda model decide: {exc}")
        return 1
    except DecisionResponseError as exc:
        _err(f"conda model decide: the engine returned an unusable answer: {exc}")
        return 1


def _cmd_chat(prefix: str, model: str, extra: list[str] | None = None) -> int:
    """INTERACTIVE chat REPL. Only text-generation engines with a native REPL (llama.cpp, MLX) have
    one; vLLM and the non-text tasks (ASR, vision) get an honest redirect to `run`/`serve` instead of
    the silent divergence the old dual-mode `run` produced.

    `extra` is the verbatim post-`--` token list, forwarded to the engine's REPL binary."""
    dispatch.MSG_PREFIX = "conda model"
    extra = extra or []
    ptr = _resolve_model(model, _load_pointers(prefix))
    if ptr is None:
        return 1

    engine = ptr.get("engine", "")
    task = ptr.get("task", "text-generation")
    if task == "decision":
        try:
            entry = serve_entry(prefix, ptr)
        except EngineDescriptorError as exc:
            _err(f"conda model chat: {exc}")
            entry = None
        _err(
            f"conda model chat: '{model}' is a decision model -- there's no chat mode."
        )
        _err(f'  one-shot:  conda model decide {model} "state" --choice ID=a,b,c')
        if entry is not None:
            _err(
                f"  endpoint:  conda model serve  {model}     (POST {entry['endpoint']})"
            )
        return 2
    if task == dispatch.TEXT_TO_IMAGE:
        _err(
            f"conda model chat: '{model}' is a text-to-image model -- there's no chat mode."
        )
        _err(f'  usage:  conda model run {model} "a red fox in snow" [-o fox.png]')
        return 2
    if task != "text-generation":
        kind = "speech-to-text" if task == "speech-to-text" else "vision"
        flag = "--audio" if task == "speech-to-text" else "--image"
        _err(f"conda model chat: '{model}' is a {kind} model -- there's no chat mode.")
        _err(f"  usage:  conda model run {model} {flag} <file>")
        return 2

    try:
        handler = _chat_handler_for(ptr, prefix)
    except EngineDescriptorError as exc:
        _err(f"conda model chat: {exc}")
        return 1
    if handler is None:
        try:
            can_serve = has_serve_path(prefix, ptr)
        except EngineDescriptorError as exc:
            _err(f"conda model chat: {exc}")
            return 1
        _err(f"conda model chat: the '{engine}' engine has no interactive REPL.")
        _err(f'  one-shot:  conda model run   {model} "your prompt"')
        if can_serve:
            _err(
                f"  endpoint:  conda model serve {model}     (then use any OpenAI client)"
            )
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
    """Start the model's descriptor-declared HTTP server in the foreground.

    Resolve the serve entry before materializing weights, then use the shared runtime hand-off.
    ``extra`` is the verbatim post-``--`` token list, forwarded when the descriptor allows it.
    """
    dispatch.MSG_PREFIX = "conda model"
    extra = extra or []
    ptr = _resolve_model(model, _load_pointers(prefix))
    if ptr is None:
        return 1

    task = ptr.get("task", "text-generation")
    engine = ptr.get("engine", "")
    try:
        entry = serve_entry(prefix, ptr)
    except EngineDescriptorError as exc:
        _err(f"conda model serve: {exc}")
        return 1
    if entry is None:
        _err(
            f"conda model: '{model}' ({task} on '{engine}') has no serve path in this POC."
        )
        _err(
            "  Serving is wired for text-generation (llama.cpp, MLX, vLLM; OpenAI-compatible)"
        )
        _err("  and decision (laya-engine, llamacpp-engine; /v1/systemone).")
        if task == dispatch.TEXT_TO_IMAGE:
            _err(
                f'  one-shot:  conda model run {model} "a red fox in snow" [-o fox.png]'
            )
        _err("  (The install succeeded -- see `conda model info " + model + "`.)")
        return 1

    try:
        check_serve_auth(ptr, entry, api_key)
    except EngineDescriptorError as exc:
        _err(f"conda model serve: {exc}")
        return 1
    weights = _ensure_weights(ptr)
    if not weights:
        if weights is not None:
            _err(f"conda model: model '{model}' declares no runnable weights")
        return 1

    from conda_model_runtime.exceptions import DecisionEngineError

    try:
        return dispatch.serve_model(prefix, ptr, host, port, api_key, extra)
    except (DecisionEngineError, EngineDescriptorError) as exc:
        _err(f"conda model serve: {exc}")
        return 1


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
    dispatch.MSG_PREFIX = "conda model"
    if not getattr(args, "cmd", None):
        _err(
            "usage: conda model {search,install,fetch,run,decide,chat,serve,list,info} ...  "
            "(try `conda model search`)"
        )
        return 2
    # search hits the channels, not an installed env -> it must NOT resolve a target prefix.
    if args.cmd == "search":
        return _cmd_search(
            args.term, getattr(args, "channels", None), getattr(args, "platform", None)
        )
    if args.cmd == "install":
        from .install import execute as execute_install

        return execute_install(args)
    prefix = _target_prefix(args)
    if args.cmd == "fetch":
        return _cmd_fetch(prefix, list(getattr(args, "models", []) or []))
    if args.cmd == "list":
        return _cmd_list(prefix, as_json=getattr(args, "json", False) is True)
    if args.cmd == "info":
        return _cmd_info(prefix, args.model)
    if args.cmd == "run":
        if getattr(args, "model_verbose", False):
            os.environ[dispatch.VERBOSE_ENV] = "1"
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
            args=args,
            output=getattr(args, "image_output", None),
        )
    if args.cmd == "decide":
        if getattr(args, "model_verbose", False):
            os.environ[dispatch.VERBOSE_ENV] = "1"
        extra = _split_passthrough()
        words = list(args.state or [])
        if extra:
            words = words[: len(words) - len(extra)]
        return _cmd_decide(prefix, args.model, args, " ".join(words), extra)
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
