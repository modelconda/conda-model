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
        present = "present" if os.path.isfile(ptr.get("weights_path", "")) else "MISSING"
        rows.append((mid, fmt, ptr.get("engine", "?"), present))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(r)).rstrip())
    return 0


def _resolve_model(model: str, pointers: dict[str, dict]) -> dict | None:
    """Find the pointer for `model`, printing a helpful miss message (incl. the -gguf gotcha)."""
    if model in pointers:
        return pointers[model]
    _err(f"conda model: no installed model named '{model}'")
    # The package is named e.g. qwen2.5-0.5b-gguf but the model id is qwen2.5-0.5b -- a common mixup.
    if model.endswith("-gguf") and model[: -len("-gguf")] in pointers:
        _err(f"  did you mean '{model[: -len('-gguf')]}'? ('-gguf' is the package name, not the model)")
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
        ("weights", "present" if os.path.isfile(ptr.get("weights_path", "")) else "MISSING"),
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

    weights = ptr.get("weights_path", "")
    if not os.path.isfile(weights):
        _err(f"conda model: weights for '{model}' are not present:")
        _err(f"  {weights}")
        _err("  (offline install? the pointer is valid but the GGUF was not fetched -- re-run online.)")
        return 1

    engine = ptr.get("engine", "")
    if engine == "llamacpp-engine":
        return _run_llamacpp(prefix, weights, prompt)
    _err(f"conda model: the '{engine}' run path is not wired in this POC (solve-only).")
    _err("  Only the llama.cpp path generates here; see 08_eval_report.md. The pointer's engine field")
    _err("  means adding a real vLLM path later is a localized change.")
    return 1


def _run_llamacpp(prefix: str, weights: str, prompt: list[str]) -> int:
    """Delegate to the engine's own `llama-run` binary. We do not reimplement inference."""
    llama_run = os.path.join(prefix, "bin", "llama-run")
    if not os.path.isfile(llama_run):
        _err(f"conda model: llama-run not found at {llama_run}")
        _err("  the engine (llamacpp-engine -> llama.cpp) is not installed in this environment.")
        return 1

    argv = [llama_run, weights, *prompt]
    # With a prompt, llama-run one-shots then would await interactive turns unless stdin is at EOF, so
    # feed it /dev/null for a clean one-shot. With no prompt, inherit stdin for native interactive chat.
    stdin = subprocess.DEVNULL if prompt else None
    try:
        return subprocess.run(argv, stdin=stdin).returncode
    except OSError as exc:
        _err(f"conda model: failed to exec llama-run: {exc}")
        return 1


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
