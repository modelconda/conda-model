"""Solve a model with a 16 GiB and an 8 GiB build under each solver and reported memory.

These cases record today's behavior so the plugin rename (and any later detector change) can be
compared against it: libmamba enforces the build's ``__gpu_mem`` constraint during the solve,
while classic picks the higher build and relies on the plugin's post-solve check to refuse it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from conda.base.context import context

BUILDS = {"gpu16_1": 16, "gpu8_0": 8}


def _record(build: str, floor: int) -> dict:
    return {
        "name": "demo-model",
        "version": "1.0",
        "build": build,
        "build_number": int(build.rsplit("_", 1)[1]),
        "depends": [],
        "constrains": [f"__gpu_mem >={floor}"],
        "subdir": "noarch",
        "noarch": "generic",
        "license": "MIT",
        "md5": "0" * 32,
        "sha256": "0" * 64,
        "size": 1,
    }


@pytest.fixture(scope="module")
def channel(tmp_path_factory):
    root = tmp_path_factory.mktemp("gpu-mem-channel")
    for subdir in {"noarch", context.subdir}:
        packages = {}
        if subdir == "noarch":
            packages = {
                f"demo-model-1.0-{build}.tar.bz2": _record(build, floor)
                for build, floor in BUILDS.items()
            }
        (root / subdir).mkdir()
        (root / subdir / "repodata.json").write_text(
            json.dumps(
                {"info": {"subdir": subdir}, "packages": packages, "packages.conda": {}}
            ),
            encoding="utf-8",
        )
    return root


def _conda(tmp_path, *args, override: str):
    env = {
        **os.environ,
        "CONDA_OVERRIDE_GPU_MEM": override,
        "CONDA_PKGS_DIRS": str(tmp_path / "pkgs"),
    }
    env.pop("CONDA_MODEL_NO_VRAM_GATE", None)
    result = subprocess.run(
        [sys.executable, "-m", "conda", *args, "--json"],
        env=env,
        capture_output=True,
        text=True,
    )
    return result.returncode, json.loads(result.stdout)


@pytest.mark.parametrize(
    ("solver", "override", "expected"),
    [
        ("classic", "24", "gpu16_1"),
        ("classic", "8", "CondaModelMemoryError"),
        ("classic", "", "gpu16_1"),
        ("libmamba", "24", "gpu16_1"),
        ("libmamba", "8", "gpu8_0"),
        ("libmamba", "", "gpu16_1"),
    ],
)
def test_two_build_solve(tmp_path, channel, solver, override, expected):
    code, data = _conda(
        tmp_path,
        "create",
        "--dry-run",
        "--override-channels",
        "-c",
        channel.as_uri(),
        "-p",
        str(tmp_path / "env"),
        "--solver",
        solver,
        "demo-model",
        override=override,
    )

    if expected in BUILDS:
        assert code == 0, data
        assert [p["build_string"] for p in data["actions"]["LINK"]] == [expected]
    else:
        assert code != 0
        assert data["exception_name"] == expected
        assert "__gpu_mem >=16" in data["message"]


@pytest.mark.parametrize(("override", "reported"), [("24", "24"), ("", None)])
def test_reported_virtual_package(tmp_path, override, reported):
    code, data = _conda(tmp_path, "info", override=override)

    assert code == 0, data
    versions = [v for name, v, _ in data["virtual_pkgs"] if name == "__gpu_mem"]
    assert versions == ([reported] if reported else [])
