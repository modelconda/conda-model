# Tests

`pixi run --locked -e dev check` runs Ruff, the format check, and pytest. Run one file with
`pixi run -e dev test -- tests/test_pointer.py`. `compat311` and `compat314` run the tests on the
oldest and newest supported Python and conda, and CI runs them on Linux, macOS, and Windows.

These tests cover the `conda model` plugin: its commands and output, installation, GPU detection,
and the VRAM gate. Tests for `conda-model-core` live in
[modelconda/conda-model-core](https://github.com/modelconda/conda-model-core), and the built
channel and end-to-end tests live in [modelconda/recipes](https://github.com/modelconda/recipes).

Tests read copies of engine descriptors and one pointer from `tests/fixtures/`, never from a recipe
tree. `tests/helpers.py` has `file_entry` and `pointer` for model fixtures, `Terminal` for a
terminal-like stream, and `ANSI_STYLE` for matching ANSI styles.
