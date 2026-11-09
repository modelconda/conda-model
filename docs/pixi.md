# Running under pixi and mamba (no plugin)

The same packages install under [pixi](https://pixi.sh) and mamba with no conda plugin.
That shows the design is a *packaging convention* rather than a conda feature:
resolution, install, and the weights handoff are all ordinary package mechanics. The `cm` command
that drives them comes from the manager-neutral `conda-model-runtime` package, so it runs under any
of conda, mamba, or pixi. This page uses pixi as the worked example.

## What made it manager-agnostic

Two mechanisms were originally conda-only. Both were reworked so a plain `pixi add` succeeds:

- **The VRAM floor moved from `depends` to `constrains`.** A floor against an *absent* virtual
  package (`__gpu_mem`) is vacuously satisfied, so it is a no-op under pixi while still enforced
  under conda plus the plugin. Conda-libmamba-solver 26.7 and newer enforce it natively when the
  plugin reports `__gpu_mem`. Earlier solver releases and the classic solver use the plugin's
  post-solve compatibility check.
- **Weight fetching left the post-link script.** It lives in the conda-free `conda-model-runtime`
  package, which fetches lazily on first use. So the pointer lands as ordinary package content and
  weights materialize on the first run.

Lazy fetching is also the default under conda: a normal model install adds the pointer without
fetching weights. With the conda plugin, `CONDA_MODEL_PREFETCH=1` opts into install-time prefetch;
only the exact value `"1"` enables it, while unset or any other value leaves it off. Conda offline
mode skips prefetch even with opt-in, and its failures never abort installation. Pixi and mamba do
not run that hook; use `cm fetch` to prepare weights explicitly.

`conda-model-runtime` ships the `cm` command, which mirrors the overlapping plugin verbs using the
*same* shared dispatch code. So a one-line task alias reads exactly like the conda side:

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

The `cm` CLI supports `list`, `run`, `chat`, `decide`, `serve`, `fetch`, and `gc`. It omits
`info`/`search`. Use `cm list` for installed model names or `cm list --json` for the
[installed-model inventory](reference/commands.md#installed-model-inventory). Channel discovery and
full pointer inspection stay with pixi (see below). Descriptor-driven `serve` reads the descriptor
installed by the engine package; `run`, `chat`, and `decide` continue to use the shared runtime
dispatch code.

## Prefetch in CI with `fetch`

`run`/`chat`/`serve`/`decide` fetch weights lazily on first use, which is unsuitable for CI because it
puts a multi-GB download on the critical path of the first request and hides a broken/offline fetch
until then.
`fetch` downloads and verifies weights **now**, as an explicit, cacheable step:

```bash
pixi run model fetch                    # prefetch every installed model
pixi run model fetch qwen2.5-0.5b       # or name specific ones
```

It reuses the same check-first materialization, so it is a no-op once weights are present, and it
**exits non-zero if any fetch fails**. A CI stage then fails instead of deferring the failure
to run time. Point the cache somewhere CI persists between runs with `CONDA_MODEL_CACHE`.

## Discovery is pixi-native

There is intentionally no `cm search`. Use pixi's own `pixi search`, with
two gotchas:

- **Quote the wildcard** (`pixi search 'qwen*'`), or your shell (zsh) tries to glob `qwen*` against
  local files and aborts before pixi runs.
- **pixi matches exact names**, so the `*` is required for a broad search (bare `qwen` errors with
  "please use a wildcard"). `pixi search qwen2.5-0.5b` (exact name) lists every build, meaning
  every quant.

Run it inside the workspace (or pass `-c ./channel`) so the local channel is in scope.

## GC is manual under pixi

pixi runs no uninstall hook, so cache reclamation is manual. The pointer must be gone before GC can
recognize its runtime-created weight files as orphaned. Keep the runtime as an explicit dependency,
remove the model, then run GC:

```bash
pixi add conda-model-runtime
pixi remove qwen2.5-0.5b
pixi run model gc
```

Without the explicit dependency, removing the last model may also remove the `cm` command.
Under conda this is automatic. The plugin's post-command hook reclaims after `conda remove`.

GC only removes digest-named files from a cache carrying the conda-model ownership marker. It
refuses an unmarked cache instead of guessing that unrelated files are safe to delete. When
`CONDA_MODEL_CACHE` is set, GC removes orphaned environment copies but leaves the shared cache itself
for the user or CI job that configured it to manage.

## Trying it against the local channel

Run `pixi run --locked --environment package build-channel` first so `./channel` exists, then point a
fresh workspace at it (use `build-forge-channel` + `./channel-forge` + conda-forge for the conda-forge
channel):

```toml
# pixi.toml
[workspace]
channels = ["./channel", "https://repo.anaconda.com/pkgs/main"]
platforms = ["osx-arm64"]   # your platform here

[dependencies]
"qwen2.5-0.5b" = "*"

[tasks]
model = "cm"
```

Then `pixi run model run qwen2.5-0.5b "What is conda?"` from the workspace directory (adjust the
channel path if your `pixi.toml` lives elsewhere in the repo).
