"""``conda model`` subcommand -- the stateless run/introspect DX verb.

This is NOT the install/resolve subcommand that was deleted on 2026-08-01 (that one did hardware-aware
engine selection, which turned out to be expressible declaratively via multi-build packages -- see
BACKLOG.md / 09_why_conda_model.md). This is the one piece those docs explicitly left open: a
stateless helper for *running* an already-installed model, plus two read-only introspection verbs.

  conda model run  <model> [prompt...]   resolve name -> weights, dispatch on engine, hand off
  conda model list                        show installed model NAMES (fixes package-vs-model confusion)
  conda model info <model>                pretty-print the conda-model.json pointer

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
    """Human status for the WEIGHTS column. A solve/gate-only engine (onnx, vLLM) fetches no weights
    on purpose, so 'MISSING' would be a lie -- report 'solve-only' for those; else present/MISSING."""
    if ptr.get("engine", "") not in _ENGINE_RUNNERS:
        return "solve-only"
    return "present" if _weights_present(ptr.get("weights_path", "")) else "MISSING"


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Add the run/list/info sub-verbs. Each takes conda-standard -n/-p env selectors."""
    sub = parser.add_subparsers(dest="cmd", metavar="{run,list,info}")

    def _add_target(p: argparse.ArgumentParser) -> None:
        # dest `name`/`prefix` so conda's determine_target_prefix() picks them up unchanged.
        p.add_argument("-n", "--name", metavar="ENV", help="target environment by name")
        p.add_argument("-p", "--prefix", metavar="PATH", help="target environment by full path")

    p_run = sub.add_parser("run", help="run an installed model (one-shot if given a prompt, else interactive)")
    _add_target(p_run)
    p_run.add_argument("model", help="model name (see `conda model list`)")
    p_run.add_argument("prompt", nargs=argparse.REMAINDER,
                       help="prompt text; omit for an interactive chat session")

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


def _cmd_list(prefix: str) -> int:
    pointers = _load_pointers(prefix)
    if not pointers:
        _err(f"conda model: no models installed in {prefix}")
        _err("  install one, e.g.: conda install -c <channel> qwen2.5-0.5b-gguf")
        return 0
    rows = [("MODEL", "FORMAT", "ENGINE", "WEIGHTS")]
    for mid, ptr in pointers.items():
        fmt = " ".join(x for x in (ptr.get("format"), ptr.get("quant")) if x) or "?"
        rows.append((mid, fmt, ptr.get("engine", "?"), _weights_status(ptr)))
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


def _cmd_run(prefix: str, model: str, prompt: list[str]) -> int:
    ptr = _resolve_model(model, _load_pointers(prefix))
    if ptr is None:
        return 1

    # Dispatch on engine FIRST. A solve/gate-only engine (onnx, vLLM) has no run path here regardless
    # of whether weights exist -- so its honest "not wired" message must win over a "weights missing"
    # complaint (those models intentionally fetch no weights). Only engines we CAN run reach the
    # weights-present check below.
    engine = ptr.get("engine", "")
    handler = _ENGINE_RUNNERS.get(engine)
    if handler is None:
        _err(f"conda model: '{model}' uses the '{engine}' engine, which is solve/gate-only in this POC.")
        _err("  Generation is wired for llama.cpp (GGUF, all platforms) and MLX (Apple Silicon). onnx /")
        _err("  vLLM install and gate on hardware but ship no run path here (no bundled generate CLI /")
        _err("  needs a CUDA server); the pointer's engine field means adding one later is localized.")
        _err("  (The install succeeded -- see `conda model info " + model + "`.)")
        return 1

    weights = ptr.get("weights_path", "")
    if not _weights_present(weights):
        _err(f"conda model: weights for '{model}' are not present:")
        _err(f"  {weights}")
        _err("  (offline install? the pointer is valid but the weights were not fetched -- re-run online.)")
        return 1

    return handler(prefix, weights, prompt)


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


def _run_llamacpp(prefix: str, weights: str, prompt: list[str]) -> int:
    """Delegate to the engine's own llama.cpp binary. We do not reimplement inference.

    llama.cpp renamed/removed binaries across versions: older builds ship ``llama-run`` (weights +
    prompt as positional args); newer builds (>=~0.0.10000) dropped it in favor of ``llama-cli``
    (``-m <weights> -p <prompt>``). We prefer ``llama-run`` when present and fall back to ``llama-cli``
    so a fresh install (which pulls the LATEST llama.cpp) still runs -- the whole point of the demo.
    """
    bindir = os.path.join(prefix, "bin")
    llama_run = os.path.join(bindir, "llama-run")
    llama_cli = os.path.join(bindir, "llama-cli")
    joined = " ".join(prompt)

    if os.path.isfile(llama_run):
        # llama-run: positional `<weights> [prompt]`, already prints only the generated text.
        argv = [llama_run, weights, *prompt]
        # With a prompt it one-shots but would then await interactive turns unless stdin is at EOF, so
        # feed /dev/null for a clean one-shot. With no prompt, inherit stdin for native interactive chat.
        stdin = subprocess.DEVNULL if prompt else None
        try:
            return subprocess.run(argv, stdin=stdin).returncode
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
    # answer. With no prompt, hand off interactively (inherit streams), same as llama-run.
    if not prompt:
        argv = [llama_cli, "-m", weights]
        try:
            return subprocess.run(argv).returncode
        except OSError as exc:
            _err(f"conda model: failed to exec llama-cli: {exc}")
            return 1

    argv = [llama_cli, "-m", weights, "-p", joined, "-n", "512", "-no-cnv", "-st",
            "--no-display-prompt"]
    try:
        # Capture stdout so we can strip llama-cli's interactive preamble and print only the generated
        # text (prompts are short + generation is quick, so buffering costs little). stderr (load logs)
        # passes through untouched; stdin from /dev/null keeps the single turn from blocking.
        proc = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
    except OSError as exc:
        _err(f"conda model: failed to exec llama-cli: {exc}")
        return 1
    print(_strip_llama_cli_banner(proc.stdout, joined), end="")
    return proc.returncode


def _run_mlx(prefix: str, weights: str, prompt: list[str]) -> int:
    """Delegate to Apple MLX's own ``mlx_lm.generate`` CLI (osx-arm64). ``weights`` is the model DIR
    (safetensors + tokenizer/config), which mlx_lm loads with ``--model <dir>``. No reimplemented
    inference -- same hand-off shape as llama.cpp, just a different runtime binary + flags."""
    mlx_gen = os.path.join(prefix, "bin", "mlx_lm.generate")
    if not os.path.isfile(mlx_gen):
        _err(f"conda model: mlx_lm.generate not found at {mlx_gen}")
        _err("  the engine (mlx-engine -> mlx-lm) is not installed in this environment (Apple Silicon only).")
        return 1
    # mlx_lm.generate takes --model (a local dir or HF repo) and --prompt. With no prompt, read one
    # from stdin so `conda model run <mlx-model>` still works interactively.
    text = " ".join(prompt) if prompt else "-"  # "-" tells mlx_lm to read the prompt from stdin
    argv = [mlx_gen, "--model", weights, "--prompt", text]
    stdin = subprocess.DEVNULL if prompt else None
    try:
        return subprocess.run(argv, stdin=stdin).returncode
    except OSError as exc:
        _err(f"conda model: failed to exec mlx_lm.generate: {exc}")
        return 1


# Engine -> run handler. onnx/vLLM are intentionally absent (solve/gate-only in this POC); adding one
# is a localized change: a new handler + this one line. The pointer's `engine` field drives dispatch.
_ENGINE_RUNNERS = {
    "llamacpp-engine": _run_llamacpp,
    "mlx-engine": _run_mlx,
}


def execute(args: argparse.Namespace) -> int:
    if not getattr(args, "cmd", None):
        _err("usage: conda model {run,list,info} ...  (try `conda model list`)")
        return 2
    prefix = _target_prefix(args)
    if args.cmd == "list":
        return _cmd_list(prefix)
    if args.cmd == "info":
        return _cmd_info(prefix, args.model)
    if args.cmd == "run":
        return _cmd_run(prefix, args.model, list(args.prompt or []))
    _err(f"conda model: unknown subcommand {args.cmd!r}")
    return 2
