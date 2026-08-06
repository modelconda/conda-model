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
step). Solve and install (`demo_solver.sh`) work with or without it.

### Run it, in two layers

**Layer 1 — the model is a dependency** (`ollama run` shape, but the model arrived as a conda dep):

```bash
conda install -c ./channel -c defaults qwen2.5-0.5b-gguf   # model + engine + real llama.cpp runtime
conda model list                                           # show installed model NAMES
conda model run qwen2.5-0.5b "In one sentence, what is conda?"   # run it by NAME (no activation)
conda model run qwen2.5-0.5b                               # no prompt → interactive chat
conda model serve qwen2.5-0.5b --port 8080                 # OpenAI-compatible endpoint at :8080/v1
```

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

## Use-case matrix

Every "solver" row below is a real `conda install --dry-run` against libmamba — nothing is mocked.
Hardware facts (`__cuda`, `__gpu_mem`) are supplied via `CONDA_OVERRIDE_*` where this host lacks a
GPU; those rows are marked **override-simulated**.

| # | Case | Command (essence) | Hardware | Result | What it proves |
|---|------|-------------------|----------|--------|----------------|
| 1 | Tool depends on a model | `install doc-summarizer` | any | **SOLVES** | One solve pulls tool + model + engine + real llama.cpp runtime via dependency edges |
| 2 | GPU-only tool, incapable host | `install gpu-rag-tool` | CUDA/VRAM off | **REFUSED** | Transitive hardware refusal: tool → model → `vllm-engine` → `__cuda`/`__gpu_mem` |
| 2b | Same tool, capable host | `install gpu-rag-tool` | CUDA 12.4 + 24 GiB *(override-simulated)* | **SOLVES** | Same command, only hardware facts changed → the gate **opens**, `vllm-engine (cuda0)` is pulled |
| 3 | Format↔engine invariant | `install some-gptq-model llamacpp-engine` | CUDA/VRAM satisfied | **REFUSED** | With hardware satisfied, *only* the format block can refuse: ggml runs GGUF, not GPTQ |
| 4 | Variant selection, no verb | `install qwen7b` | CUDA/VRAM off | **SOLVES** (`h_cpu`) | Solver picks the satisfiable build by **elimination** (h_gpu's vllm-engine is unsatisfiable) |
| 5 | Live inference (end-to-end) | `install` → `conda model run <name>` / `doc-summarizer` | any (CPU) | **GENERATES** | `conda model run` resolves name→weights via the `conda-model.json` pointer and dispatches to the engine's binary |
| 5b | Weights not fetched (offline) | as #5, but offline install | any | **CLEAN EXIT** | Best-effort fetch: install succeeds + pointer valid, weights absent → guarded message, no crash |

Rows 1–4 are `demo_solver.sh`; rows 5/5b are `demo_inference.sh`.

## Coverage & honest gaps

**Covered:** dependency resolution (1, 5), hardware refusal *and* its mirror-image permit (2, 2b),
the stable format→engine invariant isolated from the hardware gate (3), variant selection (4), live
generation (5), and the offline missing-weights path (5b).

**Not covered (and why):**

- **No real-GPU run.** Rows 2b/3 satisfy hardware via `CONDA_OVERRIDE_*`; this host has no NVIDIA
  GPU, so the vLLM *success* path is shown opening at solve time but never actually executes. A
  CUDA box is needed to confirm the runtime (see `08_eval_report.md`).
- **`__gpu_mem` detection is not exercised live.** The demos override it; the plugin's real NVML
  and Apple-Silicon Metal (`recommendedMaxWorkingSetSize`) detection paths aren't run by either demo.
- **`qwen7b` never selects `h_gpu`.** Both builds are satisfiable on capable hardware and stock
  conda has no built-in preference for the GPU build, so it is chosen only by elimination when the
  GPU build is unsatisfiable. Steering toward GPU on capable hardware needs an explicit
  build-number/track policy — see `BACKLOG.md`.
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
