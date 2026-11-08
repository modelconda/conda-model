import importlib
import io
import json
from types import SimpleNamespace

import pytest
from conda_model_plugin import search


def _record(
    name,
    *,
    version="1.0",
    build="build_0",
    subdir="linux-64",
    depends=None,
    constrains=None,
    license="MIT",
    root="https://example.invalid/channel",
):
    return SimpleNamespace(
        name=name,
        version=version,
        build=build,
        subdir=subdir,
        depends=["llamacpp-engine >=1"] if depends is None else depends,
        constrains=[] if constrains is None else constrains,
        license=license,
        url=f"{root}/{subdir}/{name}.conda" if root else None,
    )


@pytest.fixture
def query(monkeypatch):
    subdir_data = importlib.import_module("conda.core.subdir_data")
    records = []
    calls = []

    def query_all(spec, *, channels, subdirs):
        calls.append((spec, channels, subdirs))
        return records

    monkeypatch.setattr(subdir_data.SubdirData, "query_all", query_all)
    monkeypatch.setattr(search, "_load_channeldata", lambda records: {})
    return records, calls


@pytest.mark.parametrize(
    ("depends", "constrains", "expected"),
    [
        (
            ["llamacpp-engine >=1", "__gpu_mem >=4"],
            ["__gpu_mem >=8"],
            ("llamacpp-engine", "8"),
        ),
        (["mlx-engine", "__gpu_mem >=4"], [], ("mlx-engine", "4")),
        (["python >=3.10"], [], (None, None)),
    ],
    ids=["constraint-priority", "dependency-fallback", "no-engine"],
)
def test_engine_and_floor(depends, constrains, expected):
    assert search._engine_and_floor(depends, constrains) == expected


@pytest.mark.parametrize(
    ("subdirs", "expected"),
    [
        (set(search._ALL_SUBDIRS), "all"),
        (set(search._ALL_SUBDIRS) - {"win-64"}, "all except win"),
        ({"osx-arm64"}, "osx-arm64 (Apple)"),
        ({"win-64", "linux-64", "noarch"}, "linux-64, win-64"),
        ({"noarch"}, "?"),
    ],
    ids=["all", "except-windows", "apple", "list", "unknown"],
)
def test_platforms_label(subdirs, expected):
    assert search._platforms_label(subdirs) == expected


def test_load_channeldata_deduplicates_roots_and_extracts_descriptions(monkeypatch):
    records = [
        _record("a"),
        _record("b", subdir="osx-arm64"),
        _record("c", root="https://other.invalid/channel"),
        _record("d", root="https://missing.invalid/channel"),
        _record("e", root=None),
    ]
    calls = []
    payloads = {
        "https://example.invalid/channel/channeldata.json": {
            "packages": {
                "a": {"summary": "  First line\nsecond line  "},
                "b": {"description": "x" * 70},
                "empty": {"summary": "  "},
            }
        },
        "https://other.invalid/channel/channeldata.json": {
            "packages": {"a": {"summary": "Later"}, "c": {"description": "Fallback"}}
        },
    }

    def urlopen(request, *, timeout):
        calls.append((request.full_url, request.get_header("User-agent"), timeout))
        if request.full_url not in payloads:
            raise OSError("unavailable")
        return io.BytesIO(json.dumps(payloads[request.full_url]).encode())

    monkeypatch.setattr(search.urllib.request, "urlopen", urlopen)

    assert search._load_channeldata(records) == {
        "a": "First line",
        "b": "x" * 60,
        "c": "Fallback",
    }
    assert calls == [
        ("https://example.invalid/channel/channeldata.json", "conda-model-plugin", 10),
        ("https://other.invalid/channel/channeldata.json", "conda-model-plugin", 10),
        ("https://missing.invalid/channel/channeldata.json", "conda-model-plugin", 10),
    ]


def test_search_groups_builds_and_sorts_table(query, capsys):
    records, _ = query
    records.extend(
        [
            _record("zeta", depends=["mlx-engine"], license=None),
            _record("alpha", version="2.0", build="q8", constrains=["__gpu_mem >=8"]),
            _record("alpha", version="1.0", build="q4"),
            _record("alpha", version="10.0", build="q8"),
            _record("alpha", version="2.0", build="q4"),
            _record("alpha", version="2.0", build="q8", subdir="osx-arm64"),
            _record("not-a-model", depends=["python >=3.10"]),
        ]
    )

    assert search.search(None, ["test-channel"], None) == 0
    output = capsys.readouterr()
    assert output.err == ""
    assert "DESCRIPTION" not in output.out
    lines = output.out.splitlines()
    assert "MODEL PACKAGE" in lines[1]
    rows = [line.split() for line in lines[2:]]
    assert [(row[0], row[1], row[2]) for row in rows] == [
        ("alpha", "10.0", "q8"),
        ("alpha", "2.0", "q4"),
        ("alpha", "2.0", "q8"),
        ("alpha", "1.0", "q4"),
        ("zeta", "1.0", "build_0"),
    ]
    assert rows[2][3:] == ["llama.cpp", ">=8", "GB", "linux-64,", "osx-arm64", "MIT"]
    assert rows[1][3:] == ["llama.cpp", "-", "linux-64", "MIT"]
    assert rows[-1][3:] == ["mlx", "-", "linux-64", "-"]


@pytest.mark.parametrize(
    ("term", "expected"),
    [("ALPh", "alpha"), ("LLAMA.CPP", "alpha"), ("MLX", "beta")],
    ids=["name", "engine-label", "other-engine"],
)
def test_search_filters_by_name_or_engine_label(query, capsys, term, expected):
    records, _ = query
    records.extend([_record("alpha"), _record("beta", depends=["mlx-engine"])])

    assert search.search(term, ["test-channel"], None) == 0
    output = capsys.readouterr()
    assert output.err == ""
    rows = output.out.splitlines()[2:]
    assert len(rows) == 1
    assert rows[0].split()[0] == expected


@pytest.mark.parametrize("descriptions", [{}, {"alpha": "An example model"}])
def test_search_description_column_depends_on_channeldata(
    query, monkeypatch, capsys, descriptions
):
    records, _ = query
    records.extend([_record("alpha"), _record("beta", depends=["python"])])
    seen = []

    def load_channeldata(engine_records):
        seen.extend(engine_records)
        return descriptions

    monkeypatch.setattr(search, "_load_channeldata", load_channeldata)
    assert search.search(None, ["test-channel"], None) == 0
    output = capsys.readouterr()
    assert output.err == ""
    assert ("DESCRIPTION" in output.out) is bool(descriptions)
    assert ("An example model" in output.out) is bool(descriptions)
    assert seen == [records[0]]


def test_search_explicit_channels_bypass_context_and_limit_platform(query, monkeypatch):
    records, calls = query
    records.append(_record("alpha"))
    context_module = importlib.import_module("conda.base.context")

    class InaccessibleContext:
        @property
        def channels(self):
            raise AssertionError("explicit channels must bypass context.channels")

    monkeypatch.setattr(context_module, "context", InaccessibleContext())
    assert search.search(None, ["first", "second"], "osx-arm64") == 0
    assert calls == [("*", ["first", "second"], ["osx-arm64", "noarch"])]


def test_search_uses_context_channels_and_default_subdirs(query, monkeypatch):
    records, calls = query
    records.append(_record("alpha"))
    context_module = importlib.import_module("conda.base.context")
    monkeypatch.setattr(
        context_module, "context", SimpleNamespace(channels=("configured",))
    )

    assert search.search(None, None, None) == 0
    assert calls == [("*", ["configured"], [*search._ALL_SUBDIRS, "noarch"])]


def test_search_noarch_platform_is_queried_once(query):
    records, calls = query
    records.append(_record("alpha", subdir="noarch"))

    assert search.search(None, ["test-channel"], "noarch") == 0
    assert calls == [("*", ["test-channel"], ["noarch"])]


@pytest.mark.parametrize("term", [None, "missing"], ids=["empty", "unmatched-term"])
def test_search_no_matches_succeeds_and_explains_on_stderr(query, capsys, term):
    records, _ = query
    records.extend(
        [_record("alpha"), _record("not-a-model", depends=["python"])]
        if term
        else [_record("not-a-model", depends=["python"])]
    )

    assert search.search(term, ["test-channel"], None) == 0
    output = capsys.readouterr()
    assert "MODEL PACKAGE" not in output.out
    assert "No runnable models" in output.err
    assert "conda model search -c <channel>" in output.err
    if term:
        assert "match 'missing'" in output.err
    else:
        assert "dependency on a *-engine" in output.err


def test_search_failed_repodata_query_returns_error(query, monkeypatch, capsys):
    subdir_data = importlib.import_module("conda.core.subdir_data")

    def fail_query(*args, **kwargs):
        raise OSError("unavailable")

    monkeypatch.setattr(subdir_data.SubdirData, "query_all", fail_query)
    assert search.search(None, ["test-channel"], None) == 1
    output = capsys.readouterr()
    assert "could not read channel repodata" in output.err
    assert "check the channel" in output.err
    assert "MODEL PACKAGE" not in output.out
