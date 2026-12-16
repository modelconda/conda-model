# Tests

Choose the cheapest tier that can observe the behaviour. Prefer a focused pytest test for logic and contracts; use a built channel, real end-to-end flow, or hardware/release check only when the behaviour requires it. Run commands from the repository root.

The workspace requires Pixi **0.74.0 or newer**: inline `conda-pypi-map` entries require 0.71.0, and the workspace environment's `platforms` field requires 0.74.0. CI pins 0.74.0 for these checks. To avoid changing a system installation, download an official Pixi release binary to a temporary directory and invoke it by its absolute path. Use `--locked` to verify the checked-in lockfile without updating it.

Channel tasks rebuild their output directories, deleting existing contents except `src_cache`; run them in a disposable checkout if those artifacts must be preserved.

## Test tiers

1. **Pytest unit and contract tests:** `pixi run -e dev check` runs lint, format-check and pytest; use `pixi run -e dev test -- tests/runtime/test_pointer.py` for a focused test. In [tests.yml](../.github/workflows/tests.yml), `checks` runs the locked dev check; `compatibility` runs pytest in `compat310` and `compat314` on Linux, macOS and Windows. Locally, run `pixi run -e compat310 test` and `pixi run -e compat314 test` for those environments.

2. **Built channel harness:** `pixi run -e package test-channel` builds and tests `./channel` against defaults; `pixi run -e package test-forge-channel` does the same for `./channel-forge` against conda-forge. Both tasks first build the channel, including recipe metadata and package archive tests, then run [`scripts/test_recipes.py`](../scripts/test_recipes.py) to inspect repodata, solve dependencies and exercise installed packages and lifecycle behavior in clean environments. The [tests.yml](../.github/workflows/tests.yml) `packages` job builds the main channel and runs the harness with Python 3.10/classic and 3.14/libmamba; `packages-forge` builds the forge channel and runs Python 3.14/libmamba. [`scripts/test_recipe_metadata.py`](../scripts/test_recipe_metadata.py) checks rendered package identities and solve relationships without fetching weights; [`scripts/build_recipes.py`](../scripts/build_recipes.py) runs it before each channel build.

3. **End-to-end integration:** [.github/workflows/e2e.yml](../.github/workflows/e2e.yml) runs on pushes to main, pull requests and manual workflow dispatch. Its `conda-e2e` matrix builds and installs the real channel, fetches weights and runs the model and application on Linux x86/ARM, Windows x86 and macOS ARM. `airllm-cpu`, `laya-cpu`, `decision-gguf` and `diffusers-cpu` exercise real engine flows, while `mlx-e2e` runs MLX inference on Apple Silicon. Run the workflow through GitHub Actions; its job steps document the commands and prerequisites.

4. **Release and hardware checks:** run these manually when needed or via their dedicated CI jobs, using built channels and suitable hardware:
   - `pixi run -e package python scripts/test_mlx.py` installs the MLX build on osx-arm64, verifies its materialized files and runs offline inference; e2e's `mlx-e2e` builds the channel and runs it.
   - `python scripts/parity.py laya-en-421m 'laya_f16_*' 'gguf_q80_*' --probes recipes/laya-en-421m/probes.json` compares decision answers from two builds within specified tolerances, installing them or reusing `--env-a` and `--env-b`. e2e's `decision-gguf` job runs it for the Q8 and BF16 builds. Answer parity alone does not establish serve request-surface parity.
   - `pixi run -e package python scripts/test_standalone.py --executable <path>` checks bootstrap of a built standalone executable; add `--with-model` for download and warm offline inference, or `--expect-packaged-model` for package-owned weights and first-run offline inference. The reusable [standalone-build.yml](../.github/workflows/standalone-build.yml) `build` job verifies the signature and checksums and runs the script, called by `build` in [standalone.yml](../.github/workflows/standalone.yml) for the thin artifact and [standalone-offline.yml](../.github/workflows/standalone-offline.yml) for packaged weights.

## Where to add a test

Place tests by **module under test**, not by the model or engine used in a fixture.

| Module or behaviour under test | Folder |
|---|---|
| Runtime pointer validation, materialization, progress, llama.cpp decision handling and paths | `tests/runtime/` |
| The runtime's hand-off to any Python adapter (`run`, `decide`, `generate`, `serve`) | `tests/runtime/test_python_adapter.py` |
| Conda plugin commands, output, installation, GPU detection and VRAM gating | `tests/plugin/` |
| AirLLM, Laya and diffusers adapter packages: their CLIs, layout, drivers and processes | `tests/engines/` |
| Recipes and recipe-building scripts, including `scripts/parity.py` | `tests/recipes/` |
| Consumer applications and demos | `tests/apps/` |
| Project documentation and Pages checks | `tests/project/` |

Runtime path and download-size tests live in `tests/runtime/`; plugin GPU detection and VRAM gate tests live in `tests/plugin/`. Client tests read copies of engine descriptors and one pointer from `tests/runtime/fixtures/` and `tests/apps/fixtures/`, never from `recipes/`. `tests/recipes/test_engine_pointers.py` validates every real pointer and descriptor. `tests/recipes/fixtures/` holds the tiny random Z-image pointer copied into an environment by the e2e `diffusers-cpu` job for both ecosystems.

## Shared test infrastructure

Import `file_entry` and `pointer` from `tests/helpers.py` for common model fixtures, `Terminal` for a terminal-like text stream, and `ANSI_STYLE` for matching ANSI styles. Supply each engine's own pointer fields and revision; pass payload bytes to `file_entry` when the digest and size should match them.

For runtime or front-end behavior that depends on an engine's declared capabilities, install a fake engine with `adapter_descriptor`, `adapter_serve_entry`, `install_descriptor` and `install_python` rather than a checked-in recipe descriptor. Runtime tests then do not depend on any real engine. Tests that check what a recipe's descriptor declares, such as `test_python_adapter_recipes_declare_only_their_task`, read the recipe file directly.

Use `pytest.mark.posix(reason="...")` for tests requiring POSIX shell scripts, `flock` or symlinks. The `tests/conftest.py` hook skips marked tests on Windows using the marker's reason, and strict marker registration catches misspellings. The AirLLM fixture's inline skip and the demo's bash/platform check remain separate.

## Engine-test boundary

`tests/engines/` tests only the adapter packages. Some adapter tests read `MSG_PREFIX_ENV` and `VERBOSE_ENV` from `conda_model_core.dispatch`, as the adapters themselves do, and the Laya tests build requests with `conda_model_core.decision`. Those imports remain until the runtime exposes a public adapter API. Don't add runtime dispatch, front-end or recipe checks here.
