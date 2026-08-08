"""``conda model search`` -- discover INSTALLABLE models in the configured channels.

This is the discovery entry point the POC was missing: `list` only shows what is ALREADY installed
in an env, so there was no way to browse the catalog of models you could install. `search` closes
that loop (search -> conda install -> run|chat|serve).

Channel-agnostic BY DESIGN. It reads only ``repodata.json`` -- the one metadata file EVERY conda
channel serves (anaconda.org, conda-forge, a plain ``file://`` dir, an Artifactory/Nexus mirror),
because every channel is indexed to produce it. It does NOT depend on any bespoke catalog file that
would only exist for channels built by our own ``build_channel.py``. A "runnable model package" is
defined generically: one whose ``depends`` names a ``*-engine`` package (llamacpp-engine, mlx-engine,
vllm-engine, whispercpp-engine, onnx-engine). That is the same fact the solver keys on, so search and
install agree on what is runnable.

What repodata carries (and thus what we can show honestly): the engine (from ``depends``), the
version, the license, the ``__gpu_mem`` VRAM floor (also from ``depends``), and which platform subdirs
the package is published for. repodata does NOT carry a task label or a human description -- those
live in each package's own metadata, not the channel index. Where a channel ALSO serves the standard
``channeldata.json`` (emitted by ``conda index`` / ``conda build``; present on anaconda.org), we
opportunistically enrich rows with its per-package ``summary``/``description``. It is never required:
absent it, the DESCRIPTION column is simply omitted rather than faked.
"""

from __future__ import annotations

import json
import sys
import urllib.request

# The subdirs our packages target (mirrors build_channel.SUBDIRS). Used only to render the PLATFORMS
# column compactly ("all" / "all except win"): a package present in every one reads as "all".
_ALL_SUBDIRS = ["linux-64", "linux-aarch64", "osx-arm64", "osx-64", "win-64"]
_ENGINE_SUFFIX = "-engine"


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _engine_and_floor(depends: list[str]) -> tuple[str | None, str | None]:
    """From a record's ``depends``, pull the ``*-engine`` it needs and any ``__gpu_mem`` floor.

    Returns (engine_name, gpu_mem_floor) -- either may be None. The engine is the dependency whose
    (unversioned) name ends in ``-engine``; the floor is the numeric bound of a ``__gpu_mem >=N`` dep.
    """
    engine = None
    floor = None
    for dep in depends or ():
        head = str(dep).split()[0]
        if head.endswith(_ENGINE_SUFFIX):
            engine = head
        elif head == "__gpu_mem":
            # e.g. "__gpu_mem >=4" -> "4"
            parts = str(dep).replace(">=", " ").split()
            if len(parts) >= 2:
                floor = parts[-1]
    return engine, floor


# Cosmetic engine label: hide the packaging suffix so the column reads like the runtime it pulls.
_ENGINE_LABEL = {
    "llamacpp-engine": "llama.cpp",
    "mlx-engine": "mlx",
    "vllm-engine": "vllm",
    "whispercpp-engine": "whisper.cpp",
    "onnx-engine": "onnx",
}


def _platforms_label(subdirs: set[str]) -> str:
    """Render the set of subdirs a package is published for as a compact PLATFORMS cell."""
    covered = {s for s in subdirs if s in _ALL_SUBDIRS}
    if covered >= set(_ALL_SUBDIRS):
        return "all"
    missing = set(_ALL_SUBDIRS) - covered
    if missing == {"win-64"}:
        return "all except win"
    if covered == {"osx-arm64"}:
        return "osx-arm64 (Apple)"
    return ", ".join(sorted(covered)) or "?"


def _resolve_channels(channels: list[str] | None) -> list[str]:
    """The channels to search: an explicit -c list, else the user's configured channels."""
    if channels:
        return channels
    from conda.base.context import context
    # context.channels is the same ordered list `conda search`/`conda install` use by default.
    return list(context.channels)


def _channel_roots(records) -> list[str]:
    """Distinct channel ROOT urls (no subdir) seen across the records, for channeldata lookup.

    A record url is ``<root>/<subdir>/<file>``; the channel root is two path segments up. We dedupe so
    we fetch each channel's ``channeldata.json`` at most once.
    """
    roots: list[str] = []
    seen = set()
    for r in records:
        url = getattr(r, "url", None)
        if not url:
            continue
        root = url.rsplit("/", 2)[0]  # drop /<subdir>/<file>
        if root not in seen:
            seen.add(root)
            roots.append(root)
    return roots


def _load_channeldata(records) -> dict[str, str]:
    """Best-effort {package_name: description} from each channel's ``channeldata.json``.

    Standard conda file (``conda index`` output) but not universally present, so this is pure
    enrichment: any failure (absent file, network, parse) yields no entries and search still works.
    """
    out: dict[str, str] = {}
    for root in _channel_roots(records):
        url = f"{root}/channeldata.json"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "conda-model-plugin"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.load(resp)
        except Exception:
            continue  # no channeldata here -> just skip enrichment for this channel
        for name, meta in (data.get("packages") or {}).items():
            if name in out:
                continue
            desc = (meta.get("summary") or meta.get("description") or "").strip()
            if desc:
                out[name] = desc.splitlines()[0][:60]  # first line, keep the table narrow
    return out


def search(term: str | None, channels: list[str] | None, platform: str | None) -> int:
    """List installable model packages (those depending on a ``*-engine``) across the channels."""
    chans = _resolve_channels(channels)
    subdirs = [platform] if platform else _ALL_SUBDIRS
    # noarch always searched too: an engine/model could be published there.
    query_subdirs = list(dict.fromkeys(subdirs + ["noarch"]))

    from conda.core.subdir_data import SubdirData
    print(f"Searching channels: {', '.join(str(c) for c in chans)}")
    try:
        records = SubdirData.query_all("*", channels=chans, subdirs=query_subdirs)
    except Exception as exc:
        _err(f"conda model search: could not read channel repodata ({type(exc).__name__}: {exc})")
        _err("  check the channel URL(s) and your network, e.g.: conda model search -c <channel>")
        return 1

    # Group by package name, keeping the highest version and unioning the subdirs it appears in.
    from conda.models.version import VersionOrder
    models: dict[str, dict] = {}
    engine_records = []
    for r in records:
        engine, floor = _engine_and_floor(r.depends)
        if engine is None:
            continue  # not a runnable model package (no engine dep)
        engine_records.append(r)
        row = models.get(r.name)
        if row is None:
            models[r.name] = {
                "name": r.name, "version": r.version, "engine": engine,
                "floor": floor, "license": r.license or "", "subdirs": {r.subdir},
            }
        else:
            row["subdirs"].add(r.subdir)
            if VersionOrder(r.version) > VersionOrder(row["version"]):
                row.update(version=r.version, engine=engine, floor=floor,
                           license=r.license or row["license"])

    if term:
        t = term.lower()
        models = {n: row for n, row in models.items()
                  if t in n.lower() or t in _ENGINE_LABEL.get(row["engine"], row["engine"]).lower()}

    if not models:
        if term:
            _err(f"No runnable models match '{term}' in the configured channels.")
        else:
            _err("No runnable models found in the configured channels.")
            _err("  A runnable model package declares a dependency on a *-engine (e.g. llamacpp-engine).")
        _err("  Point at a channel that hosts them:  conda model search -c <channel>")
        _err("  or add it to your config:            conda config --add channels <channel>")
        return 0

    descriptions = _load_channeldata(engine_records)
    _print_table(models, descriptions, term)
    return 0


def _print_table(models: dict[str, dict], descriptions: dict[str, str], term: str | None) -> None:
    have_desc = bool(descriptions)
    header = ["MODEL PACKAGE", "VERSION", "ENGINE", "VRAM", "PLATFORMS", "LICENSE"]
    if have_desc:
        header.append("DESCRIPTION")
    rows = [header]
    for name in sorted(models):
        row = models[name]
        vram = f">={row['floor']} GB" if row["floor"] else "-"
        cells = [name, row["version"], _ENGINE_LABEL.get(row["engine"], row["engine"]),
                 vram, _platforms_label(row["subdirs"]), row["license"] or "-"]
        if have_desc:
            cells.append(descriptions.get(name, ""))
        rows.append(cells)

    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for r in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(r)).rstrip())

    n = len(models)
    print()
    noun = "model package" if n == 1 else "model packages"
    lead = f"{n} {noun}" if not term else f"{n} match" + ("" if n == 1 else "es")
    print(f"{lead}.  Install one with:  conda install -c <channel> <MODEL PACKAGE>")
    print("Then:  conda model run <name> …   |   conda model chat <name>   |   conda model serve <name>")
    if not have_desc:
        print("(Descriptions are shown when the channel serves channeldata.json.)")
