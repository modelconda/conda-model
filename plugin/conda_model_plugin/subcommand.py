"""``conda model`` subcommand -- the stateless run/introspect DX verb.

This is NOT the install/resolve subcommand that was deleted on 2026-08-01 (that one did hardware-aware
engine selection, which turned out to be expressible declaratively via multi-build packages -- see
BACKLOG.md / 09_why_conda_model.md). This is the one piece those docs explicitly left open: a
stateless helper for *running* an already-installed model, plus two read-only introspection verbs.

  conda model search [term]              discover INSTALLABLE models in the configured channels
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

It reimplements no inference: `run` reads the `conda-model.json` handoff pointer the model package's
post-link wrote, resolves the model NAME -> `weights_path`, dispatches on the pointer's `engine`, and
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
import json
import os
import subprocess
import sys
from pathlib import Path


def _weights_present(path: str) -> bool:
    """Weights may be a single file (GGUF) or a directory (multi-file MLX). Present either way."""
    return bool(path) and (os.path.isfile(path) or os.path.isdir(path))


def _weights_status(ptr: dict) -> str:
    """Human status for the WEIGHTS column. A solve/gate-only model (onnx -- no run handler for its
    engine/task) fetches no weights on purpose, so 'MISSING' would be a lie -- report 'solve-only'
    for those; else present/MISSING. Runnability is decided by the same resolver `run` uses."""
    if _run_handler_for(ptr) is None:
        return "solve-only"
    return "present" if _weights_present(ptr.get("weights_path", "")) else "MISSING"


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Add the search/run/chat/serve/list/info sub-verbs. Each takes conda-standard -n/-p selectors."""
    sub = parser.add_subparsers(dest="cmd", metavar="{search,run,chat,serve,list,info}")

    def _add_target(p: argparse.ArgumentParser) -> None:
        # dest `name`/`prefix` so conda's determine_target_prefix() picks them up unchanged.
        p.add_argument("-n", "--name", metavar="ENV", help="target environment by name")
        p.add_argument("-p", "--prefix", metavar="PATH", help="target environment by full path")

    p_search = sub.add_parser("search",
                              help="discover installable models in the configured channels")
    p_search.add_argument("term", nargs="?", default=None,
                          help="filter by substring of the package name / engine (optional)")
    p_search.add_argument("-c", "--channel", action="append", dest="channels", metavar="CHANNEL",
                          help="search this channel (repeatable); defaults to your configured channels")
    p_search.add_argument("--platform", dest="platform", default=None, metavar="SUBDIR",
                          help="search this platform subdir instead of the host's (e.g. linux-64)")

    p_run = sub.add_parser("run",
                           help="run an installed model ONE-SHOT (needs input; see `conda model chat` "
                                "for interactive)",
                           epilog="Anything after a `--` is passed verbatim to the engine's own binary "
                                  "(e.g. `conda model run qwen2.5-0.5b \"hi\" -- --temp 0.1`). vLLM "
                                  "one-shot has no CLI, so its passthrough is ignored with a note.")
    _add_target(p_run)
    p_run.add_argument("model", help="model name (see `conda model list`)")
    p_run.add_argument("--image", metavar="FILE", default=None,
                       help="image file for a vision (image-text-to-text) model")
    p_run.add_argument("--audio", metavar="FILE", default=None,
                       help="audio file for a speech-to-text model (wav/mp3/flac ...)")
    # NB: no `-p` short flag -- it is taken by the -p/--prefix env selector above.
    p_run.add_argument("--prompt", dest="prompt_opt", metavar="TEXT", default=None,
                       help="prompt text (alternative to the positional prompt)")
    # nargs="*" (not REMAINDER) so --image/--audio are parsed as flags rather than swallowed into the
    # prompt. A prompt token that starts with '-' can be passed via --prompt or after a `--` separator.
    p_run.add_argument("prompt", nargs="*",
                       help="prompt text for text-generation, or the prompt that accompanies "
                            "--image for a vision model")

    p_chat = sub.add_parser("chat",
                            help="interactive chat REPL with an installed text-generation model",
                            epilog="Anything after a `--` is passed verbatim to the engine's REPL "
                                   "binary (e.g. `conda model chat qwen2.5-0.5b -- --top-k 20`).")
    _add_target(p_chat)
    p_chat.add_argument("model", help="model name (see `conda model list`)")

    p_serve = sub.add_parser("serve",
                             help="serve an installed model over an OpenAI-compatible HTTP endpoint",
                             epilog="Anything after a `--` is passed verbatim to the engine's server "
                                    "binary (e.g. `conda model serve qwen2.5-0.5b -- -c 8192 --parallel 4`).")
    _add_target(p_serve)
    p_serve.add_argument("model", help="model name (see `conda model list`)")
    p_serve.add_argument("--host", default="127.0.0.1",
                         help="address to bind (default: 127.0.0.1; use 0.0.0.0 to expose on the network)")
    p_serve.add_argument("--port", default="8080", help="port to listen on (default: 8080)")
    p_serve.add_argument("--api-key", default=None,
                         help="require this API key (llama.cpp only; MLX's server has no auth flag)")

    p_list = sub.add_parser("list", help="list installed models in the target environment")
    _add_target(p_list)

    p_info = sub.add_parser("info", help="show the conda-model.json pointer for a model")
    _add_target(p_info)
    p_info.add_argument("model", help="model name (see `conda model list`)")


def _target_prefix(args: argparse.Namespace) -> str:
    """Resolve -n/-p/active-env to a prefix using conda's own logic (matches the rest of conda)."""
    from conda.base.context import context, determine_target_prefix
    return str(determine_target_prefix(context, args))


def _load_pointers(prefix: str) -> dict[str, dict]:
    """Return {model_id: pointer_dict} for every conda-model.json under the env's share dir."""
    base = Path(prefix) / "share" / "conda-model"
    out: dict[str, dict] = {}
    for path in sorted(glob.glob(str(base / "*" / "conda-model.json"))):
        try:
            with open(path) as fh:
                ptr = json.load(fh)
        except (OSError, ValueError):
            continue
        # Trust the on-disk directory name as the canonical id (it is what `run <name>` keys on),
        # falling back to the pointer's model_id.
        mid = Path(path).parent.name or ptr.get("model_id", "?")
        out[mid] = ptr
    return out


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _cmd_search(term: str | None, channels: list[str] | None, platform: str | None) -> int:
    """Discover installable models in the channels (repodata-based; channel-agnostic). See search.py."""
    from . import search
    return search.search(term, channels, platform)


def _cmd_list(prefix: str) -> int:
    pointers = _load_pointers(prefix)
    if not pointers:
        _err(f"conda model: no models installed in {prefix}")
        _err("  discover installable models:  conda model search")
        _err("  then install one, e.g.:       conda install -c <channel> qwen2.5-0.5b-gguf")
        return 0
    rows = [("MODEL", "FORMAT", "ENGINE", "TASK", "WEIGHTS")]
    for mid, ptr in pointers.items():
        fmt = " ".join(x for x in (ptr.get("format"), ptr.get("quant")) if x) or "?"
        rows.append((mid, fmt, ptr.get("engine", "?"),
                     ptr.get("task", "text-generation"), _weights_status(ptr)))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(r)).rstrip())
    return 0


def _resolve_model(model: str, pointers: dict[str, dict]) -> dict | None:
    """Find the pointer for `model`, printing a helpful miss message (incl. the -gguf gotcha)."""
    if model in pointers:
        return pointers[model]
    _err(f"conda model: no installed model named '{model}'")
    # The PACKAGE is named e.g. qwen2.5-0.5b-gguf / phi-3-mini-onnx, but the MODEL id drops the engine
    # suffix (qwen2.5-0.5b / phi-3-mini) -- a common mixup. Suggest the id for any known format suffix.
    for suffix in ("-gguf", "-onnx", "-mlx"):
        if model.endswith(suffix) and model[: -len(suffix)] in pointers:
            _err(f"  did you mean '{model[: -len(suffix)]}'? ('{suffix}' is the package name, not the model)")
            break
    if pointers:
        _err("  installed models: " + ", ".join(sorted(pointers)))
    else:
        _err("  no models are installed in this environment (see `conda model list`)")
    return None


def _cmd_info(prefix: str, model: str) -> int:
    ptr = _resolve_model(model, _load_pointers(prefix))
    if ptr is None:
        return 1
    fields = [
        ("model_id", ptr.get("model_id", model)),
        ("format", " ".join(x for x in (ptr.get("format"), ptr.get("quant")) if x)),
        ("engine", ptr.get("engine")),
        ("task", ptr.get("task", "text-generation")),
        ("weights_path", ptr.get("weights_path")),
        ("weights", _weights_status(ptr)),
        ("source_url", ptr.get("source_url")),
        ("source_revision", ptr.get("source_revision")),
        ("source_sha256", ptr.get("source_sha256")),
        ("license", ptr.get("license")),
    ]
    width = max(len(k) for k, _ in fields)
    for key, val in fields:
        if val:
            print(f"  {key.ljust(width)} : {val}")
    return 0


def _cmd_run(prefix: str, model: str, text: str = "", image: str | None = None,
             audio: str | None = None, extra: list[str] | None = None) -> int:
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
        _err(f"conda model: '{model}' ({task} on '{engine}') is solve/gate-only in this POC.")
        _err("  Running is wired for: text-generation (llama.cpp GGUF all platforms, MLX on Apple,")
        _err("  vLLM on a CUDA box), speech-to-text (whisper.cpp), and image-text-to-text (llama.cpp")
        _err("  vision). onnx installs and gates on hardware but ships no run path here; the pointer's")
        _err("  engine/task fields mean adding one later is a localized change.")
        _err("  (The install succeeded -- see `conda model info " + model + "`.)")
        return 1

    # Validate the task-appropriate input BEFORE the weights check so the usage guidance (what kind of
    # input this model wants, and that chat exists) is what the user sees first.
    if task == "speech-to-text":
        if not audio:
            _err(f"conda model run: '{model}' is a speech-to-text model -- it needs an audio file.")
            _err(f"  usage:  conda model run {model} --audio <file.wav|mp3|flac ...>")
            return 2
    elif task == "image-text-to-text":
        if not image:
            _err(f"conda model run: '{model}' is a vision model -- it needs an image (run is one-shot).")
            _err(f"  usage:  conda model run {model} --image <file> [\"prompt\"]")
            return 2
    else:  # text-generation
        if not text:
            _err(f"conda model run: '{model}' needs input (run is one-shot).")
            _err(f"  text:   conda model run {model} \"your prompt\"")
            _err(f"  chat:   conda model chat {model}          (interactive session)")
            _err(f"  serve:  conda model serve {model}         (HTTP endpoint)")
            return 2

    weights = ptr.get("weights_path", "")
    if not _weights_present(weights):
        _err(f"conda model: weights for '{model}' are not present:")
        _err(f"  {weights}")
        _err("  (offline install? the pointer is valid but the weights were not fetched -- re-run online.)")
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
        _err(f"  one-shot:  conda model run   {model} \"your prompt\"")
        _err(f"  endpoint:  conda model serve {model}     (then use any OpenAI client)")
        return 2

    weights = ptr.get("weights_path", "")
    if not _weights_present(weights):
        _err(f"conda model: weights for '{model}' are not present:")
        _err(f"  {weights}")
        _err("  (offline install? the pointer is valid but the weights were not fetched -- re-run online.)")
        return 1

    return handler(prefix, weights, extra)


def _cmd_serve(prefix: str, model: str, host: str, port: str, api_key: str | None,
               extra: list[str] | None = None) -> int:
    """Start the resolved engine's OpenAI-compatible HTTP server for `model`, in the foreground.

    Same resolve->dispatch->hand-off shape as `run`, but the target binary is the engine's own
    server (`llama-server` / `mlx_lm.server`) instead of its one-shot generate CLI. This crosses the
    former "no inference-server lifecycle" scope line on purpose (see 09_why_conda_model.md): the
    endpoint is the standard way to wire a local model into an app/SDK, and both engines already ship
    the server, so it stays a thin hand-off -- we run it in the foreground (Ctrl-C stops it) and
    manage no daemon or persistent state ourselves.

    `extra` is the verbatim post-`--` token list, forwarded to the engine's server binary (e.g.
    `-c 8192`, `--parallel 4` for llama-server)."""
    extra = extra or []
    ptr = _resolve_model(model, _load_pointers(prefix))
    if ptr is None:
        return 1

    engine = ptr.get("engine", "")
    handler = _ENGINE_SERVERS.get(engine)
    if handler is None:
        _err(f"conda model: '{model}' uses the '{engine}' engine, which has no serve path in this POC.")
        _err("  Serving is wired for llama.cpp (GGUF, all platforms), MLX (Apple Silicon), and vLLM")
        _err("  (a CUDA box). onnx installs and gates on hardware but ships no server hand-off here.")
        _err("  (The install succeeded -- see `conda model info " + model + "`.)")
        return 1

    weights = ptr.get("weights_path", "")
    if not _weights_present(weights):
        _err(f"conda model: weights for '{model}' are not present:")
        _err(f"  {weights}")
        _err("  (offline install? the pointer is valid but the weights were not fetched -- re-run online.)")
        return 1

    return handler(prefix, weights, host, port, api_key, extra)


def _serve_llamacpp(prefix: str, weights: str, host: str, port: str, api_key: str | None,
                    extra: list[str] | None = None) -> int:
    """Hand off to llama.cpp's own OpenAI-compatible server (`llama-server`). No reimplemented server."""
    llama_server = os.path.join(prefix, "bin", "llama-server")
    if not os.path.isfile(llama_server):
        _err(f"conda model: llama-server not found at {llama_server}")
        _err("  the engine (llamacpp-engine -> llama.cpp) is not installed in this environment.")
        return 1
    argv = [llama_server, "-m", weights, "--host", host, "--port", port]
    if api_key:
        argv += ["--api-key", api_key]
    argv += extra or []  # verbatim native flags after `--` (e.g. -c 8192, --parallel 4)
    _err(f"conda model: serving on http://{host}:{port}/v1 (OpenAI-compatible; Ctrl-C to stop)")
    try:
        return subprocess.run(argv).returncode
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        _err(f"conda model: failed to exec llama-server: {exc}")
        return 1


def _serve_mlx(prefix: str, weights: str, host: str, port: str, api_key: str | None,
               extra: list[str] | None = None) -> int:
    """Hand off to Apple MLX's own OpenAI-compatible server (`mlx_lm.server`, osx-arm64)."""
    mlx_server = os.path.join(prefix, "bin", "mlx_lm.server")
    if not os.path.isfile(mlx_server):
        _err(f"conda model: mlx_lm.server not found at {mlx_server}")
        _err("  the engine (mlx-engine -> mlx-lm) is not installed in this environment (Apple Silicon only).")
        return 1
    if api_key:
        # mlx_lm.server has no auth flag; refuse rather than silently serve an unauthenticated endpoint.
        _err("conda model: --api-key is not supported by the MLX server (mlx_lm.server has no auth flag).")
        return 1
    argv = [mlx_server, "--model", weights, "--host", host, "--port", port]
    argv += extra or []  # verbatim native flags after `--`
    _err(f"conda model: serving on http://{host}:{port}/v1 (OpenAI-compatible; Ctrl-C to stop)")
    try:
        return subprocess.run(argv).returncode
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        _err(f"conda model: failed to exec mlx_lm.server: {exc}")
        return 1


def _serve_vllm(prefix: str, weights: str, host: str, port: str, api_key: str | None,
                extra: list[str] | None = None) -> int:
    """Hand off to vLLM's own OpenAI-compatible server (`vllm serve`, CUDA box only). No reimplemented
    server. `weights` is the model DIR. `vllm serve <model> --host --port [--api-key]` is vLLM's
    canonical serving entry point; --api-key is natively supported (unlike the MLX server)."""
    vllm = os.path.join(prefix, "bin", "vllm")
    if not os.path.isfile(vllm):
        _err(f"conda model: vllm not found at {vllm}")
        _err("  the engine (vllm-engine -> vllm) is not installed in this environment")
        _err("  (vLLM's GPU build is available on linux-64 with CUDA; refused on other platforms).")
        return 1
    argv = [vllm, "serve", weights, "--host", host, "--port", port]
    if api_key:
        argv += ["--api-key", api_key]
    argv += extra or []  # verbatim native flags after `--` (e.g. --max-model-len, --tensor-parallel-size)
    _err(f"conda model: serving on http://{host}:{port}/v1 (OpenAI-compatible; Ctrl-C to stop)")
    try:
        return subprocess.run(argv).returncode
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        _err(f"conda model: failed to exec vllm serve: {exc}")
        return 1


def _strip_llama_cli_banner(out: str, prompt: str) -> str:
    """Return only the generated text from llama-cli's one-shot stdout.

    llama-cli (conversation/-st mode) prints an interactive-UI preamble (a logo, a build/model header,
    an "available commands:" list) then echoes the prompt as ``> <prompt>``, THEN the answer, then a
    ``[ Prompt: .. t/s ]`` timing line and ``Exiting...``. We keep the slice between the prompt-echo
    and the timing/exit trailer. If we can't find the markers (a future llama.cpp reshuffle), we return
    the raw output rather than risk swallowing the answer -- degrade to noisy, never to empty.
    """
    lines = out.splitlines()
    start = None
    for i, ln in enumerate(lines):
        s = ln.strip()
        # The prompt echo line: "> <prompt>" (prompt may be truncated/wrapped, so match the "> " lead
        # and, when possible, the prompt text). Take the LAST such line before generation.
        if s.startswith(">"):
            start = i
    if start is None:
        return out  # markers gone -> don't risk hiding the answer
    body = []
    for ln in lines[start + 1:]:
        s = ln.strip()
        if s.startswith("[ Prompt:") or s == "Exiting..." or s.startswith("[ EOG"):
            break
        body.append(ln)
    text = "\n".join(body).strip()
    return (text + "\n") if text else out


def _run_llamacpp(prefix: str, weights: str, prompt: str, extra: list[str] | None = None) -> int:
    """ONE-SHOT delegate to the engine's own llama.cpp binary. We do not reimplement inference.

    llama.cpp renamed/removed binaries across versions: older builds ship ``llama-run`` (weights +
    prompt as positional args); newer builds (>=~0.0.10000) dropped it in favor of ``llama-cli``
    (``-m <weights> -p <prompt>``). We prefer ``llama-run`` when present and fall back to ``llama-cli``
    so a fresh install (which pulls the LATEST llama.cpp) still runs -- the whole point of the demo.
    Interactive chat lives in ``_chat_llamacpp``; this path always has a prompt (``_cmd_run`` guards).
    ``extra`` = user's post-`--` native flags, appended so they reach the llama.cpp binary.
    """
    extra = extra or []
    bindir = os.path.join(prefix, "bin")
    llama_run = os.path.join(bindir, "llama-run")
    llama_cli = os.path.join(bindir, "llama-cli")

    if os.path.isfile(llama_run):
        # llama-run: positional `<weights> <prompt>`, already prints only the generated text. It would
        # await interactive turns unless stdin is at EOF, so feed /dev/null for a clean one-shot.
        argv = [llama_run, weights, prompt, *extra]
        try:
            return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
        except OSError as exc:
            _err(f"conda model: failed to exec llama-run: {exc}")
            return 1

    if not os.path.isfile(llama_cli):
        _err(f"conda model: no llama.cpp runner found in {bindir} (looked for llama-run, llama-cli)")
        _err("  the engine (llamacpp-engine -> llama.cpp) is not installed in this environment.")
        return 1

    # llama-cli (newer llama.cpp, which dropped llama-run): flag-based, and -no-cnv alone never exits,
    # so we need -st (single-turn) -- but that boots conversation mode, which prints an interactive-UI
    # banner ("available commands: /read /glob ...") and echoes the prompt as "> <prompt>" before the
    # answer. We capture stdout and strip that preamble.
    # `extra` (user's post-`--` flags) go LAST so they win on conflict. Caveat: a flag that re-enables
    # conversation mode (undoing our -no-cnv/-st) can break the one-shot stdout-stripping below -- a
    # documented limit of passthrough on this path, not something we guard against.
    argv = [llama_cli, "-m", weights, "-p", prompt, "-n", "512", "-no-cnv", "-st",
            "--no-display-prompt", *extra]
    try:
        # Capture stdout so we can strip llama-cli's interactive preamble and print only the generated
        # text (prompts are short + generation is quick, so buffering costs little). stderr (load logs)
        # passes through untouched; stdin from /dev/null keeps the single turn from blocking.
        proc = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
    except OSError as exc:
        _err(f"conda model: failed to exec llama-cli: {exc}")
        return 1
    print(_strip_llama_cli_banner(proc.stdout, prompt), end="")
    return proc.returncode


def _chat_llamacpp(prefix: str, weights: str, extra: list[str] | None = None) -> int:
    """INTERACTIVE llama.cpp chat: hand off with inherited streams so the engine owns the REPL. Prefer
    ``llama-run`` (older builds), fall back to ``llama-cli -m`` (newer builds, native conversation UI).
    ``extra`` = user's post-`--` native flags, appended verbatim."""
    extra = extra or []
    bindir = os.path.join(prefix, "bin")
    llama_run = os.path.join(bindir, "llama-run")
    llama_cli = os.path.join(bindir, "llama-cli")
    base = [llama_run, weights] if os.path.isfile(llama_run) else [llama_cli, "-m", weights]
    argv = [*base, *extra]
    if not os.path.isfile(argv[0]):
        _err(f"conda model: no llama.cpp runner found in {bindir} (looked for llama-run, llama-cli)")
        _err("  the engine (llamacpp-engine -> llama.cpp) is not installed in this environment.")
        return 1
    _err("conda model: interactive chat (llama.cpp). Ctrl-C or the engine's own exit command to quit.")
    try:
        return subprocess.run(argv).returncode
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        _err(f"conda model: failed to exec {os.path.basename(argv[0])}: {exc}")
        return 1


def _run_mlx(prefix: str, weights: str, prompt: str, extra: list[str] | None = None) -> int:
    """ONE-SHOT delegate to Apple MLX's ``mlx_lm.generate`` (osx-arm64). ``weights`` is the model DIR
    (safetensors + tokenizer/config), loaded with ``--model <dir>``. No reimplemented inference --
    same hand-off shape as llama.cpp. Interactive chat is ``_chat_mlx`` (``mlx_lm.chat``); this path
    always has a prompt (``_cmd_run`` guards). ``extra`` = user's post-`--` native flags, appended."""
    bindir = os.path.join(prefix, "bin")
    mlx_gen = os.path.join(bindir, "mlx_lm.generate")
    if not os.path.isfile(mlx_gen):
        _err(f"conda model: mlx_lm.generate not found at {mlx_gen}")
        _err("  the engine (mlx-engine -> mlx-lm) is not installed in this environment (Apple Silicon only).")
        return 1
    argv = [mlx_gen, "--model", weights, "--prompt", prompt, *(extra or [])]
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
    except OSError as exc:
        _err(f"conda model: failed to exec mlx_lm.generate: {exc}")
        return 1


def _chat_mlx(prefix: str, weights: str, extra: list[str] | None = None) -> int:
    """INTERACTIVE MLX chat: hand off to ``mlx_lm.chat`` (a real REPL) with inherited streams.

    NOT ``mlx_lm.generate --prompt -``: ``-`` is a literal prompt string to mlx_lm (not a stdin
    sentinel), so that loaded the model then blocked forever awaiting an EOF that never comes on a
    TTY -- the "hangs with no chat interface" bug (fixed 2026-08-06). mlx_lm has no stdin-prompt
    convention, so interactive mode needs the dedicated chat REPL."""
    bindir = os.path.join(prefix, "bin")
    mlx_chat = os.path.join(bindir, "mlx_lm.chat")
    if not os.path.isfile(mlx_chat):
        _err(f"conda model: mlx_lm.chat not found at {mlx_chat}")
        _err("  the engine (mlx-engine -> mlx-lm) is not installed in this environment (Apple Silicon only).")
        return 1
    _err("conda model: interactive chat (MLX). Ctrl-C or the engine's own exit command to quit.")
    argv = [mlx_chat, "--model", weights, *(extra or [])]
    try:
        return subprocess.run(argv).returncode
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        _err(f"conda model: failed to exec mlx_lm.chat: {exc}")
        return 1


def _run_vllm(prefix: str, weights: str, prompt: str, extra: list[str] | None = None) -> int:
    """ONE-SHOT delegate to the engine's own vLLM runtime (CUDA box only).

    `weights` is the model DIR (multi-file safetensors + tokenizer/config, like MLX). vLLM ships no
    one-shot `generate` CLI, so we hand off to a tiny inline driver via the env's own python:
    `python -c "from vllm import LLM, SamplingParams; ..."`. This is still delegation (vLLM does all
    inference), not reimplemented inference -- the same shape as the llama.cpp/MLX hand-offs, just
    that vLLM's one-shot entry point is its Python API rather than a shipped binary. vLLM has no
    interactive REPL, so `conda model chat` on a vLLM model redirects here / to `serve`; this path
    always has a prompt (`_cmd_run` guards).

    NOTE: unverifiable on non-CUDA hosts (vLLM is CUDA-only); the argv/driver is asserted by tests,
    the actual generation runs on a GPU box.
    """
    py = os.path.join(prefix, "bin", "python")
    if not os.path.isfile(py):
        _err(f"conda model: python not found at {py} (the '{prefix}' env is incomplete).")
        return 1
    if extra:
        # This path is an inline `python -c` driver, not a flag-taking CLI, so there is nowhere to
        # forward native flags. Say so plainly rather than silently dropping them, then generate anyway.
        _err("conda model: extra args after -- are ignored for vLLM one-shot (no CLI); "
             "use 'conda model serve' for a tunable vLLM endpoint.")
    # Inline one-shot driver: load the model DIR, generate once, print only the completion text.
    driver = (
        "import sys\n"
        "from vllm import LLM, SamplingParams\n"
        "weights, prompt = sys.argv[1], sys.argv[2]\n"
        "llm = LLM(model=weights)\n"
        "out = llm.generate([prompt], SamplingParams(max_tokens=512))\n"
        "print(out[0].outputs[0].text)\n"
    )
    argv = [py, "-c", driver, weights, prompt]
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
    except OSError as exc:
        _err(f"conda model: failed to exec the vLLM driver: {exc}")
        return 1


def _run_whispercpp(prefix: str, weights: str, audio: str, extra: list[str] | None = None) -> int:
    """ASR (speech->text): hand off to whisper.cpp's own `whisper-cli`. No reimplemented inference.

    `audio` is a path to an AUDIO FILE (wav/mp3/...), supplied via `conda model run <model> --audio`
    and presence-checked by `_cmd_run`. `weights` is the single ggml model file. We hand off to the
    engine's own binary WITHOUT editorializing its output: no `-nt` (timestamps are whisper-cli's
    default) and no `-np`/quiet flags (the model-load / Metal / timing diagnostics on stderr ARE the
    native `whisper-cli` experience). What the user sees is exactly what running `whisper-cli` directly
    would produce.
    whisper.cpp renamed its one-shot binary `main` -> `whisper-cli`; we prefer the new name, fall back
    to `main`.
    """
    bindir = os.path.join(prefix, "bin")
    whisper = os.path.join(bindir, "whisper-cli")
    if not os.path.isfile(whisper):
        legacy = os.path.join(bindir, "main")
        whisper = legacy if os.path.isfile(legacy) else whisper
    if not os.path.isfile(whisper):
        _err(f"conda model: whisper-cli not found in {bindir}")
        _err("  the engine (whispercpp-engine -> whisper.cpp) is not installed in this environment.")
        return 1

    if not os.path.isfile(audio):
        _err(f"conda model: audio file not found: {audio}")
        return 1

    argv = [whisper, "-m", weights, "-f", audio, *(extra or [])]  # native flags after `--` (e.g. -t 8)
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
    except OSError as exc:
        _err(f"conda model: failed to exec whisper-cli: {exc}")
        return 1


def _find_gguf_pair(weights_dir: str) -> tuple[str | None, str | None]:
    """In a vision model DIR, split the GGUFs into (model, mmproj). The projector is the file whose
    name contains 'mmproj'; the model is the other .gguf. Returns (model, mmproj), either may be None."""
    ggufs = sorted(glob.glob(os.path.join(weights_dir, "*.gguf")))
    mmproj = next((f for f in ggufs if "mmproj" in os.path.basename(f).lower()), None)
    model = next((f for f in ggufs if f != mmproj), None)
    return model, mmproj


def _run_llamacpp_mtmd(prefix: str, weights: str, image: str, prompt: str = "",
                       extra: list[str] | None = None) -> int:
    """VISION (image+text->text): hand off to llama.cpp's OWN multimodal binary `llama-mtmd-cli`.

    Same llama.cpp package/engine as the text path -- just a different shipped binary. `weights` is the
    model DIR holding two GGUFs: the quantized model + an `mmproj` vision projector (both required to
    load a vision model). `image` is the image file (supplied via `--image`, presence-guarded by
    `_cmd_run`); `prompt` is the optional accompanying text (default to a generic 'describe').
    """
    bindir = os.path.join(prefix, "bin")
    mtmd = os.path.join(bindir, "llama-mtmd-cli")
    if not os.path.isfile(mtmd):
        _err(f"conda model: llama-mtmd-cli not found in {bindir}")
        _err("  the engine (llamacpp-engine -> llama.cpp) is installed but ships no multimodal binary;")
        _err("  a newer llama.cpp build is needed for vision (image-text-to-text).")
        return 1

    model, mmproj = _find_gguf_pair(weights)
    if not model or not mmproj:
        _err(f"conda model: vision model needs a model .gguf + an mmproj projector .gguf in {weights}")
        _err(f"  found: model={model!r} mmproj={mmproj!r}")
        return 1
    if not os.path.isfile(image):
        _err(f"conda model: image file not found: {image}")
        return 1
    prompt = prompt or "Describe this image."

    argv = [mtmd, "-m", model, "--mmproj", mmproj, "--image", image, "-p", prompt, *(extra or [])]
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
    except OSError as exc:
        _err(f"conda model: failed to exec llama-mtmd-cli: {exc}")
        return 1


# Engine -> run handler for TEXT GENERATION. onnx is intentionally absent (solve/gate-only in this
# POC -- no bundled ONNX generate CLI); adding one is a localized change: a new handler + one line.
# For text-gen the pointer's `engine` field drives dispatch (three engines, one task); non-text tasks
# dispatch on `task` below. vLLM's run path is one-shot only and CUDA-box only (its GPU runtime is
# linux-64 + CUDA), so it hands off to a tiny inline `from vllm import LLM` driver via the env python.
_ENGINE_RUNNERS = {
    "llamacpp-engine": _run_llamacpp,
    "mlx-engine": _run_mlx,
    "vllm-engine": _run_vllm,
}

# Task -> run handler for NON-TEXT modalities. The pointer's `task` field selects the I/O shape:
# speech-to-text takes an audio file (whisper.cpp); image-text-to-text takes an image + prompt on the
# SAME llama.cpp engine (its `llama-mtmd-cli` binary). text-to-speech (llama-tts, file-out) is the
# next slot -- a handler + one line here -- once a TTS model is pinned in the roster. This is what
# makes the run verb modality-general: text-gen keys on engine, everything else keys on task.
_TASK_RUNNERS = {
    "speech-to-text": _run_whispercpp,
    "image-text-to-text": _run_llamacpp_mtmd,
}

# Engine -> INTERACTIVE chat handler (`conda model chat`). Only the text engines with a native REPL
# appear: llama.cpp (llama-run/llama-cli) and MLX (mlx_lm.chat). vLLM has no REPL (its interactive
# story is the OpenAI-compatible `serve` endpoint), and the non-text tasks (ASR, vision) are one-shot
# file transforms -- both get an honest redirect from `_cmd_chat` rather than a table entry.
_ENGINE_CHAT = {
    "llamacpp-engine": _chat_llamacpp,
    "mlx-engine": _chat_mlx,
}


def _run_handler_for(ptr: dict):
    """Resolve the pointer to a run handler, or None if this model is solve/gate-only here.

    Text generation has three engines (llama.cpp, MLX, vLLM) for one task, so it dispatches on
    `engine`; every other modality dispatches on `task`. Keeping both tables behind one resolver means
    `_weights_status` and `_cmd_run` agree on exactly what is runnable."""
    task = ptr.get("task", "text-generation")
    if task == "text-generation":
        return _ENGINE_RUNNERS.get(ptr.get("engine", ""))
    return _TASK_RUNNERS.get(task)

# Engine -> serve handler (OpenAI-compatible HTTP endpoint). TEXT GENERATION ONLY, on purpose: an
# OpenAI-compatible chat endpoint is a text-gen contract, and the non-text runners (whisper.cpp ASR,
# llama.cpp vision) are one-shot file transforms with no standard streaming-server analogue here. So
# serve stays keyed on `engine` (llama.cpp, MLX, vLLM) and the non-text tasks are DELIBERATELY absent
# -- `conda model serve <whisper|vision model>` hits the honest "no serve path in this POC" message,
# like onnx, rather than a crash. (whisper.cpp does ship whisper-server; wiring an ASR HTTP endpoint
# is a future slot, not a gap.)
_ENGINE_SERVERS = {
    "llamacpp-engine": _serve_llamacpp,
    "mlx-engine": _serve_mlx,
    "vllm-engine": _serve_vllm,
}


def _split_passthrough() -> list[str]:
    """Tokens after the FIRST standalone ``--`` in argv -> forwarded verbatim to the engine binary.

    conda parses with its own top-level parser but leaves ``sys.argv`` intact (conda/cli/main.py uses
    ``sys.argv[1:]``), and argparse folds everything after a standalone ``--`` into our ``nargs="*"``
    prompt rather than erroring -- but that merge LOSES the ``--`` boundary in the parsed Namespace.
    So we recover the passthrough slice from the raw argv here. `run` trims this same tail back off the
    parsed prompt (the two agree: the post-`--` tokens are exactly the prompt's suffix)."""
    raw = sys.argv[1:]
    if "--" in raw:
        return raw[raw.index("--") + 1:]
    return []


def execute(args: argparse.Namespace) -> int:
    if not getattr(args, "cmd", None):
        _err("usage: conda model {search,run,chat,serve,list,info} ...  (try `conda model search`)")
        return 2
    # search hits the channels, not an installed env -> it must NOT resolve a target prefix.
    if args.cmd == "search":
        return _cmd_search(args.term, getattr(args, "channels", None), getattr(args, "platform", None))
    prefix = _target_prefix(args)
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
        return _cmd_run(prefix, args.model, text=text, image=args.image, audio=args.audio, extra=extra)
    if args.cmd == "chat":
        return _cmd_chat(prefix, args.model, extra=_split_passthrough())
    if args.cmd == "serve":
        return _cmd_serve(prefix, args.model, args.host, args.port, args.api_key,
                          extra=_split_passthrough())
    _err(f"conda model: unknown subcommand {args.cmd!r}")
    return 2
