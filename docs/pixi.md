# Running under pixi and mamba (no plugin)

The same packages install under [pixi](https://pixi.sh) and mamba without the conda plugin. Solving,
installing, and handing the weights to the engine all use ordinary package mechanics, so the design
is a packaging convention that any conda package manager can use. The `cm` command that runs the
models comes from the `conda-model-core` package, which doesn't depend on conda, so it works under
conda, mamba, and pixi alike. This page uses pixi as the example.

## What makes it work without conda

Two mechanisms used to need conda. Both were changed so a plain `pixi add` succeeds:

- The GPU memory floor moved from `depends` to `constrains`. A constraint on a virtual package that
  isn't present (`__gpu_mem`) is always satisfied, so pixi ignores it, while conda with the plugin
  still enforces it. conda-libmamba-solver 26.7 and newer enforce it natively when the plugin
  reports `__gpu_mem`. Earlier solver releases and the classic solver use the plugin's post-solve
  compatibility check.
- Weight fetching moved out of the post-link script into `conda-model-core`, which downloads the
  weights on first use. The pointer is installed as ordinary package content, and the weights
  arrive on the first run.

conda also fetches lazily by default: installing a model adds the pointer without downloading the
weights. With the conda plugin, `CONDA_MODEL_PREFETCH=1` turns on fetching at install time. Only the
exact value `"1"` turns it on. conda's offline mode skips it, and a failed prefetch never aborts the
installation. pixi and mamba don't run that hook, so use `cm fetch` to download the weights
explicitly.

`cm` offers the verbs it shares with the plugin, and both run the same dispatch code. With a
one-line task alias, the pixi commands read like the conda ones:

```toml
# pixi.toml
[dependencies]
"qwen2.5-0.5b" = "*"

[tasks]
model = "cm"   # `pixi run model <verb>` mirrors `conda model <verb>`
```

```bash
pixi search 'qwen*'                                 # discover — see the note below
pixi add qwen2.5-0.5b                           # solve succeeds (VRAM floor is a no-op here)
pixi run model run  qwen2.5-0.5b "What is conda?"    # lazy-fetches, then generates
pixi run model chat qwen2.5-0.5b                     # interactive REPL
pixi run model serve qwen2.5-0.5b --port 8080        # OpenAI-compatible endpoint
pixi run model list --json
```

`cm` supports `list`, `run`, `chat`, `decide`, `serve`, `fetch`, and `gc`, but not `info` or
`search`. Use `cm list` for the installed model names, or `cm list --json` for the
[installed-model inventory](reference/commands.md#installed-model-inventory). Searching channels and
reading the full pointer are left to pixi, as described below. `serve` reads the descriptor that the
engine package installs, and `run`, `chat`, and `decide` use the dispatch code in
`conda-model-core`.

## Prefetch in CI with `fetch`

`run`, `chat`, `serve`, and `decide` download the weights on first use. In CI that puts a download of
several GB in front of the first request, and a broken or offline download only shows up then.
`fetch` downloads and verifies the weights right away, as an explicit step you can cache:

```bash
pixi run model fetch                    # prefetch every installed model
pixi run model fetch qwen2.5-0.5b       # or name specific ones
```

It uses the same materialization as a run, which checks for existing files first, so it does nothing
once the weights are present. It exits with a non-zero status if any download fails, so the CI step
fails right there instead of at run time. To keep the cache between CI runs, point
`CONDA_MODEL_CACHE` at a directory the CI system persists.

## Searching uses pixi

There's no `cm search` on purpose. Use `pixi search`, and keep two things in mind:

- Quote the wildcard (`pixi search 'qwen*'`). Otherwise your shell, such as zsh, tries to expand
  `qwen*` against local files and fails before pixi runs.
- pixi matches exact names, so a broad search needs the `*`. A bare `qwen` fails with "please use a
  wildcard". `pixi search qwen2.5-0.5b`, with the exact name, lists every build, which means every
  quantization.

Run it inside a workspace that lists the `modelconda` channel, as shown below.

## Cleaning up the cache under pixi

pixi runs no uninstall hook, so you reclaim cache space by hand. The pointer has to be gone before
GC can tell that its weight files are no longer used. Keep `conda-model-core` as an explicit
dependency, remove the model, and then run GC:

```bash
pixi add conda-model-core
pixi remove qwen2.5-0.5b
pixi run model gc
```

Without the explicit dependency, removing the last model can also remove the `cm` command. Under
conda this happens automatically: the plugin's post-command hook cleans up after `conda remove`.

GC only removes files named by their digest, and only from a cache that carries the conda-model
ownership marker. It refuses to touch a cache without the marker, rather than assume that unrelated
files are safe to delete. When `CONDA_MODEL_CACHE` is set, GC removes copies in environments that are
no longer used, and leaves the shared cache to the user or CI job that set it up.

## A workspace with a model

The `modelconda` channel is built against conda-forge, so list both channels:

```toml
# pixi.toml
[workspace]
channels = ["modelconda", "conda-forge"]
platforms = ["osx-arm64"]   # your platform here

[dependencies]
"qwen2.5-0.5b" = "*"

[tasks]
model = "cm"
```

Then run `pixi run model run qwen2.5-0.5b "What is conda?"` from the workspace directory. To try
packages you built yourself from [modelconda/recipes](https://github.com/modelconda/recipes), put the
path to its `channel-forge` directory in front of `modelconda`.
