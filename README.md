# conda-model

A proof-of-concept that **a model belongs in your dependency graph** — installed, matched to a
compatible inference engine, and gated on hardware by the *stock* conda/libmamba solver, with no
special `conda model` verb. See `09_why_conda_model.md` for the argument and `06_poc_design.md` for
the design.

## Quick start

```bash
python build_channel.py     # build the local ./channel (real .tar.bz2 packages + repodata)
conda install -n base -c "file://$PWD/channel" -c defaults conda-model-plugin  # the run verb, via conda (no pip)
./demo_solver.sh            # narrated solver walkthrough (dry-run; no weights fetched)
./demo_inference.sh         # end-to-end: install -> fetch weights -> generate text (network on 1st run)
```

The `conda model` run verb comes from the `conda-model-plugin` package — it lives in the same channel
as the models and installs with plain `conda install` (this project assumes conda; there is no pip
step). Solve and install (`demo_solver.sh`) work with or without it. The same channel is also
**pixi-compatible with no plugin** — see [Same experience under pixi](#same-experience-under-pixi-no-conda-plugin).

### Run it, in two layers

**Layer 1 — the model is a dependency** (`ollama run` shape, but the model arrived as a conda dep):

```bash
conda install -c ./channel -c defaults qwen2.5-0.5b-gguf   # model + engine + real llama.cpp runtime
conda model list                                           # show installed model NAMES
conda model run qwen2.5-0.5b "In one sentence, what is conda?"   # run it by NAME (no activation)
conda model run qwen2.5-0.5b                               # no prompt → interactive chat
conda model serve qwen2.5-0.5b --port 8080                 # OpenAI-compatible endpoint at :8080/v1
```

**It's not only text.** The same machinery carries other modalities, because the runtime the solver
already picks (`llama.cpp`) is itself polyglot and its sibling `whisper.cpp` is one `conda install`
away. Nothing new in the resolver, fetch, or pointer — only a `task` field that tells the run verb
the I/O shape:

```bash
conda install -c ./channel -c defaults whisper-base-en-ggml   # ASR: pulls whispercpp-engine -> whisper.cpp
conda model run whisper-base-en ./clip.wav                    # audio in -> transcript on stdout

conda install -c ./channel -c defaults qwen2-vl-2b-gguf       # vision: SAME llamacpp-engine, no new engine
conda model run qwen2-vl-2b ./photo.jpg "What is in this image?"   # image + prompt in -> text out
```

Vision reuses the *identical* `llamacpp-engine` the text models pull — `conda model run` just hands
off to that package's own `llama-mtmd-cli` binary instead of `llama-run`. ASR is a sibling engine
(`whispercpp-engine → whisper.cpp`) with single-file `ggml` weights on the existing fetch path.
`whisper.cpp` has no upstream `win-64` build, so the model is emitted into every subdir *except*
`win-64` — a `CONDA_SUBDIR=win-64` solve is honestly refused (PackagesNotFound), the same platform
gate the MLX model uses off Apple Silicon. `conda model serve` stays **text-generation only** by
design (like the ONNX/vLLM solve-only entries): the non-text tasks give an honest "no serve path"
message rather than a fake endpoint.

**Choosing a quantization.** Each GGUF model ships as one conda *build* per quant (the same model,
different weight file). A bare install resolves to the **default** quant (`Q4_K_M` — smaller, faster)
by build number; selecting a higher-quality quant is **explicit**, exactly like picking a
conda-forge CUDA build — conda never silently upgrades you:

```bash
conda install -c ./channel -c defaults qwen2.5-0.5b-gguf          # default quant (Q4_K_M)
conda install -c ./channel -c defaults "qwen2.5-0.5b-gguf=*=q8_0" # explicit: the larger Q8_0 build
```

This is standard conda build-variant selection (the prefix.dev "models as conda packages"
quant-variant pattern); see `recipe-examples/qwen2.5-0.5b-gguf/` for the recipe form. The quant is
selected explicitly (a bare install takes the default quant by build number); the solver validates
the pick against the metadata but never silently swaps one weight file for another.

The MLX model carries the same quant axis (`conda install "qwen2.5-0.5b-mlx=*=8bit"`) — MLX quants
are separate HF repos rather than files in one repo, but the packaging and selection are identical.
The ONNX model is single-build on purpose: its upstream variants are hardware subfolders (a hardware
axis, already covered by `onnx-engine`'s cpu/cuda builds), not quants, and it is solve/gate-only here.

**Layer 2 — an app depends on a model** (what a model server structurally cannot package):

```bash
conda install -c ./channel -c defaults doc-summarizer   # brings the tool + its model + engine
doc-summarizer "long text to summarize ..."             # a real app that ships its model as a dep
```

conda-model does **not** reimplement inference. Its lane ends at the `conda-model.json` pointer conda
wrote (`weights_path` + `engine`); generation is delegated to llama.cpp's own shipped binary
`llama-run`. The one gap is that `llama-run` takes a weights *path*, not our model *name* — so the
plugin ships a `conda model run` subcommand that reads the pointer, maps a bare model name → its
weights path, dispatches on the pointer's `engine`, and hands off to the engine's own `llama-run`. It
loads in `base`, so it needs **no `conda activate`** — orchestration (our lane), not inference.
`conda model serve` is the same hand-off pointed at the engine's own OpenAI-compatible server
(`llama-server`/`mlx_lm.server`), run in the foreground — a standard endpoint for wiring the model
into an app, with conda still owning no daemon or runtime state. `conda model list`/`info` round out
the verb. `doc-summarizer` is the app layer: it reads the same
pointer and delegates to `llama-run` by absolute path (on **stock conda, no plugin**) — an app that
declares its model in its dependency graph.

### Same experience under pixi (no conda plugin)

The packages are **pixi-compatible with no plugin**. Two conda-only mechanisms were made
manager-agnostic to get there: the `__gpu_mem` VRAM floor moved from `depends` to `constrains` (a
floor against an *absent* virtual package is vacuously satisfied — a no-op under pixi, still enforced
under conda + plugin), and weight fetch moved out of a post-link script into a conda-free
`conda-model-runtime` package that fetches lazily on first use. So a `pixi add` solve **succeeds**,
the pointer lands as ordinary package content, and weights materialize on the first run.

`conda-model-runtime` ships a `$PREFIX/bin/conda-model` that mirrors the plugin's verbs off the
*same* shared dispatch code, so a one-line `pixi.toml` task alias reads exactly like the conda side:

```toml
[dependencies]
"qwen2.5-0.5b-gguf" = "*"

[tasks]
model = "conda-model"   # so `pixi run model <verb>` mirrors `conda model <verb>`
```

```bash
pixi search 'qwen*'                                          # discover models — see the note below
pixi add qwen2.5-0.5b-gguf                                    # solve succeeds (floor is a no-op here)
pixi run model fetch                                          # prefetch ALL installed models (CI) — see below
pixi run model run   qwen2.5-0.5b "In one sentence, what is conda?"   # lazy-fetches, then generates
pixi run model chat  qwen2.5-0.5b                             # interactive REPL
pixi run model serve qwen2.5-0.5b --port 8080                # OpenAI-compatible endpoint
```

**Prefetch in CI with `fetch`.** `run`/`chat`/`serve` materialize weights lazily on first use, which
is wrong for CI: it puts a multi-GB download on the critical path of the first request and hides a
broken/offline fetch until then. `conda model fetch` (`pixi run model fetch`) downloads + verifies
weights **now**, as an explicit, cache-able step — bare it prefetches every installed model, or name
specific ones (`pixi run model fetch qwen2.5-0.5b`). It reuses the same check-first materialization,
so it's a no-op once weights are present, and it **exits non-zero if any fetch fails** so a CI stage
fails loudly instead of deferring the failure to run time. Point the cache somewhere your CI caches
between runs with `CONDA_MODEL_CACHE`.

**Discovery is pixi-native.** There is intentionally no `conda-model search`: the run verbs
(run/chat/serve/gc) are shared with the plugin, but discovery/introspection stays where each manager
already does it. Use pixi's own `pixi search` — with two gotchas. **Quote the wildcard**
(`pixi search 'qwen*'`), or your shell (zsh) tries to glob `qwen*` against local files and aborts
before pixi runs; and pixi does **exact-name** matching, so the `*` is required for a broad search
(bare `qwen` errors with "please use a wildcard"). `pixi search` shows one row per package at the
latest version; `pixi search qwen2.5-0.5b-gguf` (exact name) lists every build, i.e. every quant.
Run it inside the workspace (or pass `-c ./channel`) so the local channel is in scope. The plugin's
`conda model search` adds a model-filtered, per-quant table view on the conda side.

**GC under pixi is manual** (pixi runs no uninstall hook). Reclaim the shared weights cache with
`pixi run model gc` — **run it *before* `pixi remove <model>`**: the model transitively pulls
`conda-model-runtime`, so removing the model also removes the `conda-model` tool that implements
the task. (Or just `rm -rf <root>/conda-model-cache`.) Under conda this is automatic — the plugin's
post-command GC reclaims after `conda remove`.

## Use-case matrix

Every "solver" row below is a real `conda install --dry-run` against libmamba — nothing is mocked.
Hardware facts (`__cuda`, `__gpu_mem`) are supplied via `CONDA_OVERRIDE_*` where this host lacks a
GPU; those rows are marked **override-simulated**.

| # | Case | Command (essence) | Hardware | Result | What it proves |
|---|------|-------------------|----------|--------|----------------|
| 1 | Tool depends on a model | `install doc-summarizer` | any | **SOLVES** | One solve pulls tool + model + engine + real llama.cpp runtime via dependency edges |
| 2 | GPU-only model, incapable host | `install qwen2.5-7b-gptq` | CUDA/VRAM off | **REFUSED** | Transitive hardware refusal: model → `vllm-engine` → `__cuda`/`__gpu_mem` |
| 2b | Same model, capable host | `install qwen2.5-7b-gptq` | linux-64, CUDA 12.4 + 24 GiB *(override-simulated)* | **SOLVES** | Same command, only hardware facts changed → the gate **opens**, `vllm-engine (cuda0)` + real `vllm` are pulled |
| 3 | Format↔engine invariant | `install qwen2.5-7b-gptq llamacpp-engine` | linux-64, CUDA/VRAM satisfied | **REFUSED** | With hardware satisfied, *only* the format block can refuse: ggml runs GGUF, not GPTQ |
| 4 | Explicit format, no auto-pick | `install qwen2.5-7b-gguf` vs `qwen2.5-7b-gptq` | any / linux-64+GPU | **user chooses** | The format is named explicitly (`-gguf` → llama.cpp, `-gptq` → vLLM); hardware only **refuses** an unsatisfiable pick, it never silently picks an engine for you |
| 5 | Live inference (end-to-end) | `install` → `conda model run <name>` / `doc-summarizer` | any (CPU) | **GENERATES** | `conda model run` resolves name→weights via the `conda-model.json` pointer and dispatches to the engine's binary |
| 5b | Weights not fetched (offline) | as #5, but offline install | any | **CLEAN EXIT** | Best-effort fetch: install succeeds + pointer valid, weights absent → guarded message, no crash |
| 6 | ASR, a sibling engine | `install whisper-base-en-ggml` | mac/linux | **SOLVES** | Same solve machinery, new modality: pulls `whispercpp-engine → whisper.cpp` in one solve |
| 6b | ASR platform gate | same, `CONDA_SUBDIR=win-64` | win-64 | **REFUSED** | `whisper.cpp` has no win-64 build → PackagesNotFound, an honest platform gate (mirrors MLX off macOS) |
| 7 | Vision, the SAME engine | `install qwen2-vl-2b-gguf` | any (VRAM≥4) | **SOLVES** | Image-text-to-text on the *identical* `llamacpp-engine`; run hands off to its `llama-mtmd-cli` — the dependency you already declared is multi-modal |

Rows 1–4 are `demo_solver.sh`; rows 5/5b are `demo_inference.sh`. Rows 6–7 (multi-modal) are
covered by `test_poc.py` (cases W/W2/V); `serve` is deliberately text-generation only.

## Coverage & honest gaps

**Covered:** dependency resolution (1, 5), hardware refusal *and* its mirror-image permit (2, 2b),
the stable format→engine invariant isolated from the hardware gate (3), explicit-format selection (4), live
generation (5), and the offline missing-weights path (5b).

**Not covered (and why):**

- **No real-GPU run.** Rows 2b/3 satisfy hardware via `CONDA_OVERRIDE_*`; this host has no NVIDIA
  GPU, so the vLLM *success* path is shown opening at solve time but never actually executes. A
  CUDA box is needed to confirm the runtime (see `08_eval_report.md`).
- **`__gpu_mem` detection is not exercised live.** The demos override it; the plugin's real NVML
  and Apple-Silicon Metal (`recommendedMaxWorkingSetSize`) detection paths aren't run by either demo.
- **No auto engine-selection (by design).** An earlier draft shipped one model in two builds
  (`h_cpu`→llama.cpp / `h_gpu`→vLLM) and let the solver pick. That was removed: llama.cpp runs on
  GPUs too, so on capable hardware *both* builds are satisfiable and stock conda has no built-in
  preference — the pick is arbitrary and silently overrides the user's engine choice. The shipped
  design makes the format/engine **explicit in the model name** (`-gguf` → llama.cpp, `-gptq` →
  vLLM); hardware virtual packages only ever **refuse** an unsatisfiable pick, they never choose one.
- **`GGUF → vLLM` is deliberately not blocked.** It is a version-pinned *soft* cell (out-of-tree
  experimental plugin), not an architectural invariant, so it is intentionally left unencoded
  (`build_channel.py` header).
- **Weights integrity (sha256 verify-or-fail).** Implemented in the post-link but not surfaced as
  its own demo case.

## What is / isn't a core-conda capability

Everything above runs on the **stock** solver over ordinary packages. **Resolution, install, and the
weights handoff need no plugin** — Layer 2's `doc-summarizer` proves it, running on stock conda via an
absolute-path `llama-run` handoff. The plugin adds three things on top:

1. **`__gpu_mem` virtual package (RESOLUTION).** The single *capability* gap: core conda gates on GPU
   *presence* (`__cuda`) but not *capacity*. The plugin reports GPU-addressable memory as a solvable
   fact (discrete VRAM via NVML; Apple Silicon via Metal `recommendedMaxWorkingSetSize`).
2. **`conda model run/list/info` subcommand (RUN DX).** A `conda_subcommands` hook that reads the
   `conda-model.json` pointer, resolves a bare model *name* → its weights path, dispatches on the
   pointer's `engine`, and hands off to the engine's own `llama-run`. It reimplements no inference; it
   is the name→path *orchestration* `llama-run` itself lacks. Because it loads in `base` it needs no
   `conda activate` — the run *verb* is the one run-path convenience the plugin provides (install and
   solve don't use it, and Layer 2 runs without it).
3. **Weights prefetch with a live progress bar (UX/PERF).** The model package's post-link *can* fetch
   weights, but conda captures its stdout and flushes it only after it exits — so a multi-minute
   download looks like a silent hang. The plugin runs a `conda_pre_transaction_actions` hook (live
   stdout, before link) that streams the weights into the shared cache with a real progress bar.

   This is a **hybrid**: the plugin only *pre-populates* the content-addressed cache; the post-link
   remains the owner of "make weights usable in this env" (verify + hardlink + pointer) and is the
   fallback when the plugin is absent (stock conda). They coordinate through the sha-named cache
   file — the post-link's `if [ ! -f CACHED ]` guard skips downloading when the plugin already
   fetched it, so there is never a double download. The prefetch is best-effort: offline or any
   error, it stays silent and the post-link fallback takes over; the install always succeeds.
   Disable it (post-link-only) with `CONDA_MODEL_NO_PREFETCH=1`.

See `plugin/conda_model_plugin/` (`gpu_mem.py`, `subcommand.py`, `fetch.py`, `announce.py`, `gc.py`).
