"""``conda model search`` -- discover INSTALLABLE models in the configured channels.

This is the discovery entry point the POC was missing: `list` only shows what is ALREADY installed
in an env, so there was no way to browse the catalog of models you could install. `search` closes
that loop (search -> conda install -> run|chat|serve).

Channel-agnostic BY DESIGN. It reads only ``repodata.json`` -- the one metadata file EVERY conda
channel serves (anaconda.org, conda-forge, a plain ``file://`` dir, an Artifactory/Nexus mirror),
because every channel is indexed to produce it. It does NOT depend on any bespoke catalog file that
would only exist for channels built by our own ``build_channel.py``. A "runnable model package" is
defined generically: one whose ``depends`` names a ``*-engine`` package (llamacpp-engine, mlx-engine,
vllm-engine, whispercpp-engine, onnx-engine, airllm-engine, laya-engine, diffusers-engine). That is the same fact the
solver keys on, so search and install agree on what is runnable.

What repodata carries (and thus what we can show honestly): the engine (from ``depends``), the
version, the BUILD string, the license, the ``__gpu_mem`` VRAM floor (from ``constrains`` now, with a
``depends`` fallback for un-rebuilt channels), and which platform subdirs the package is published for. We list one row per published build -- so every
quantization variant (``q4_k_m``, ``q8_0``, ``4bit``, ``int4`` ...) shows as its own line, the way
``conda search`` lists each build rather than collapsing to one line per package. repodata does NOT
carry a task label or a human description -- those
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


def _engine_and_floor(
    depends: list[str], constrains: list[str] | None = None
) -> tuple[str | None, str | None]:
    """Pull the ``*-engine`` a record needs (from ``depends``) and any ``__gpu_mem`` floor.

    Returns (engine_name, gpu_mem_floor) -- either may be None. The engine is the dependency whose
    (unversioned) name ends in ``-engine``. The VRAM floor is now shipped in ``constrains`` (a
    constrains entry against an absent virtual package is vacuously satisfied, so it is a pixi-safe
    no-op yet still enforced when the plugin exports ``__gpu_mem``). We scan ``constrains`` first, then
    fall back to scanning ``depends`` so an un-rebuilt channel (floor still in ``depends``) keeps
    rendering its VRAM column. The engine name always comes from ``depends``.
    """
    engine = None
    floor = None

    def _floor_of(specs):
        for spec in specs or ():
            if str(spec).split()[0] == "__gpu_mem":
                parts = str(spec).replace(">=", " ").split()  # "__gpu_mem >=4" -> "4"
                if len(parts) >= 2:
                    return parts[-1]
        return None

    for dep in depends or ():
        head = str(dep).split()[0]
        if head.endswith(_ENGINE_SUFFIX):
            engine = head
    floor = _floor_of(constrains) or _floor_of(depends)
    return engine, floor


# Cosmetic engine label: hide the packaging suffix so the column reads like the runtime it pulls.
_ENGINE_LABEL = {
    "llamacpp-engine": "llama.cpp",
    "mlx-engine": "mlx",
    "vllm-engine": "vllm",
    "whispercpp-engine": "whisper.cpp",
    "onnx-engine": "onnx",
    "airllm-engine": "airllm",
    "laya-engine": "laya",
    "diffusers-engine": "diffusers",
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
            req = urllib.request.Request(
                url, headers={"User-Agent": "conda-model-plugin"}
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.load(resp)
        except Exception:
            continue  # no channeldata here -> just skip enrichment for this channel
        for name, meta in (data.get("packages") or {}).items():
            if name in out:
                continue
            desc = (meta.get("summary") or meta.get("description") or "").strip()
            if desc:
                out[name] = desc.splitlines()[0][
                    :60
                ]  # first line, keep the table narrow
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
        _err(
            f"conda model search: could not read channel repodata ({type(exc).__name__}: {exc})"
        )
        _err(
            "  check the channel URL(s) and your network, e.g.: conda model search -c <channel>"
        )
        return 1

    # Group by (name, version, BUILD) so every published build -- i.e. every quantization variant
    # (q4_k_m, q8_0, 4bit, int4, ...) -- is its own row, mirroring how `conda search` lists each build
    # rather than collapsing to one line per package. The build string is platform-independent for
    # these model packages (the same quant ships across subdirs), so we still union the subdirs a given
    # build appears in into one compact PLATFORMS cell instead of emitting a duplicate row per subdir.
    models: dict[tuple[str, str, str], dict] = {}
    engine_records = []
    for r in records:
        engine, floor = _engine_and_floor(r.depends, getattr(r, "constrains", None))
        if engine is None:
            continue  # not a runnable model package (no engine dep)
        engine_records.append(r)
        key = (r.name, r.version, r.build)
        row = models.get(key)
        if row is None:
            models[key] = {
                "name": r.name,
                "version": r.version,
                "build": r.build,
                "engine": engine,
                "floor": floor,
                "license": r.license or "",
                "subdirs": {r.subdir},
            }
        else:
            row["subdirs"].add(r.subdir)

    if term:
        t = term.lower()
        models = {
            k: row
            for k, row in models.items()
            if t in row["name"].lower()
            or t in _ENGINE_LABEL.get(row["engine"], row["engine"]).lower()
        }

    if not models:
        if term:
            _err(f"No runnable models match '{term}' in the configured channels.")
        else:
            _err("No runnable models found in the configured channels.")
            _err(
                "  A runnable model package declares a dependency on a *-engine (e.g. llamacpp-engine)."
            )
        _err("  Point at a channel that hosts them:  conda model search -c <channel>")
        _err(
            "  or add it to your config:            conda config --add channels <channel>"
        )
        return 0

    descriptions = _load_channeldata(engine_records)
    _print_table(models, descriptions)
    return 0


def _sort_key(row: dict):
    """Order the exploded rows: by package name, then newest version first, then build string.

    VersionOrder gives correct numeric ordering (so 1.0.0 sorts above 0.9.0); we negate it via a
    reverse marker rather than sorting the whole table descending, because name must stay ascending.
    """
    from conda.models.version import VersionOrder

    return (row["name"], _RevVersion(VersionOrder(row["version"])), row["build"])


class _RevVersion:
    """Wrap a VersionOrder so it sorts DESCENDING within an otherwise ascending sort key."""

    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __lt__(self, other):
        return self.v > other.v

    def __eq__(self, other):
        # Needed so tuple-key comparison of two same-version rows falls THROUGH to the BUILD element;
        # without it, identity-based inequality would short-circuit and leave builds unsorted.
        return self.v == other.v


def _print_table(models: dict[tuple, dict], descriptions: dict[str, str]) -> None:
    have_desc = bool(descriptions)
    header = [
        "MODEL PACKAGE",
        "VERSION",
        "BUILD",
        "ENGINE",
        "VRAM",
        "PLATFORMS",
        "LICENSE",
    ]
    if have_desc:
        header.append("DESCRIPTION")
    rows = [header]
    for row in sorted(models.values(), key=_sort_key):
        vram = f">={row['floor']} GB" if row["floor"] else "-"
        cells = [
            row["name"],
            row["version"],
            row["build"] or "-",
            _ENGINE_LABEL.get(row["engine"], row["engine"]),
            vram,
            _platforms_label(row["subdirs"]),
            row["license"] or "-",
        ]
        if have_desc:
            cells.append(descriptions.get(row["name"], ""))
        rows.append(cells)

    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for r in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(r)).rstrip())
