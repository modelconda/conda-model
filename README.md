# conda-model

A proof-of-concept for shipping **machine-learning models as conda packages** — so a model is a
resolvable dependency, matched to a compatible engine and gated on hardware by the stock conda solver.

## The idea

A model is never used alone. It needs an inference engine that can load its format, and that
combination only runs on hardware with enough capability (GPU, VRAM). Today those three things —
model, engine, hardware — are matched by hand, out of band, and the failure shows up at runtime.

conda is already a **hardware-aware, multi-language package manager**: it resolves native libraries,
Python, and CUDA together, and it introspects the machine through virtual packages (`__cuda`,
`__osx`, `__archspec`). That makes it well suited to this problem — a model, its engine, and a
hardware gate are just ordinary `depends` edges the solver already knows how to satisfy or refuse.
Packaging models this way also puts them inside conda's **secure supply chain**: curated, versioned,
pinned by checksum, and reproducible from a lockfile.

This repo is a POC of exactly that: a **channel of models as conda packages**. Each model package
ships a small, versioned pointer rather than the weights themselves. Readers validate the pointer
before fetching and verifying its files on first use. The channel spans five engines, a roster of
models across five vendors and four modalities (text, speech, vision, embedding), and consumer apps
that ship a model as a dependency — including **`notes-qa`**, a RAG tool that resolves two models, a
vector store, and a PDF parser in one solve. The full list is in the
[package catalog](docs/packages.md), and the accepted pointer shape is in the
[pointer contract](docs/how-it-works.md#2-the-pointer-file).

It is **intentionally backward compatible** — the packages resolve, install, and run on stock conda
with nothing extra. A `conda-model-plugin` *enhances* the experience without being required: it adds
a `__gpu_mem` virtual package (a VRAM-aware hardware gate) and syntactic sugar for interacting with
models (`conda model run`, `search`, `serve`, …).

**Where the weights live is a separate decision.** The package pins a *reference* — a repo, an
immutable revision, and a sha256 — and any HTTPS host can serve the bytes. The same mechanism supports
two supply-chain stories: a public **model-forge** channel whose references point at Hugging Face, or
an Anaconda-hosted **`anaconda-models`** channel where Anaconda hosts the weights end to end.

## Quickstart

Build the demo channel once (writes `./channel`; installs nothing):

```bash
python scripts/build_channel.py
```

> The commands below use `-c ./channel -c defaults`; a shipped product would say `-c model-forge`.
> Real inference runs on CPU/Metal here. The GPU-only paths (vLLM) resolve and gate correctly on any
> machine, and run for real on an NVIDIA host — the transcripts in this repo were captured on an
> Apple-Silicon Mac, so their *GPU-success* rows were recorded with a `CONDA_OVERRIDE_CUDA` hint that
> stands in for a GPU the capture host didn't have. The refusals are real everywhere.

### Conda — with the plugin

The plugin adds the `__gpu_mem` gate and the `conda model` verb. It's a conda package in the channel,
so it installs with plain `conda install` (no pip):

#### 1. Install the plugin into base

```bash
conda install -n base -c ./channel -c defaults conda-model-plugin
```

#### 2. Create a working env to install models into

```bash
conda create -n ml -y python=3.13
conda activate ml
```

#### 3. Discover models in the channel

```console
$ conda model search qwen
Searching channels: ./channel, defaults
MODEL PACKAGE      VERSION  BUILD   ENGINE     VRAM   PLATFORMS                 LICENSE
qwen2.5-0.5b-gguf  1.0.0    q4_k_m  llama.cpp  4 GB   osx-arm64,linux-64,...    apache-2.0
qwen2.5-0.5b-gguf  1.0.0    q8_0    llama.cpp  4 GB   osx-arm64,linux-64,...    apache-2.0
qwen2.5-7b-gguf    1.0.0    q4_k_m  llama.cpp  8 GB   osx-arm64,linux-64,...    apache-2.0
qwen2.5-7b-gptq    1.0.0    int4    vLLM       16 GB  linux-64                  apache-2.0
```

#### 4. Install a model

The solver pulls a compatible engine + the real runtime in one solve:

```console
$ conda install -c ./channel -c defaults qwen2.5-0.5b-gguf
The following NEW packages will be INSTALLED:
  qwen2.5-0.5b-gguf  channel::qwen2.5-0.5b-gguf-1.0.0-q4_k_m
  llamacpp-engine    channel::llamacpp-engine-0.3.0
  llama.cpp          pkgs/main::llama.cpp-0.0.6188-cpu_accelerate_...
```

#### 5. Run it by name

Weights fetch + verify on first use, then hand off to the engine:

```console
$ conda model run qwen2.5-0.5b "In one sentence, what is conda?"
Conda is a package manager for Python that allows for the easy installation of
packages and managing dependencies.
```

#### Other verbs

```bash
conda model list                            # installed model names
conda model chat  qwen2.5-0.5b              # interactive REPL
conda model serve qwen2.5-0.5b --port 8080  # OpenAI-compatible endpoint (text-generation only)
conda model info  qwen2.5-0.5b              # print the pointer
conda model fetch                           # prefetch + verify all installed models (for CI)
```

```console
$ conda model list
MODEL         FORMAT       ENGINE           WEIGHTS
qwen2.5-0.5b  gguf Q4_K_M  llamacpp-engine  present
```

The `WEIGHTS` column reports `not fetched` when no declared file is present, `incomplete` when only
part of the declared set is present or a file has the wrong type or size, `present` when every
declared file is present with the expected size, and `solve-only` when the pointer declares no
files. `fetch`, `run`, `chat`, and `serve` verify every file's size and SHA-256 before use.

#### It won't install where it can't run

A GPU-only model transitively requires a GPU; on a machine without one the install is refused at
solve time, before anything lands (GPTQ → vllm-engine → `__cuda`):

```console
$ conda install -c ./channel -c defaults qwen2.5-7b-gptq
LibMambaUnsatisfiableError: nothing provides __cuda >=12 needed by vllm-engine
```

### Conda — without the plugin

Because the approach is backward compatible, everything installs and runs on stock conda. You lose
the `conda model` sugar and the `__gpu_mem` gate; discovery uses stock `conda search`, and the
conda-free `conda-model` CLI (shipped by every engine as `conda-model-runtime`) drives the models:

```bash
conda create -n ml -y python=3.13
conda activate ml

conda search -c ./channel -c defaults 'qwen*'    # stock discovery
conda install -c ./channel -c defaults qwen2.5-0.5b-gguf
```

```console
$ conda-model run qwen2.5-0.5b "In one sentence, what is conda?"
Conda is a package manager for Python that allows for the easy installation of
packages and managing dependencies.
```

The `__cuda` presence gate still refuses a GPU-only model here — that's stock conda. The only thing
the plugin's `__gpu_mem` adds on top is a *capacity* (VRAM) check; without it, a model still solves,
it just skips the VRAM floor. An app that ships a model as a dependency (`doc-summarizer`) likewise
runs on stock conda: it reads the same pointer and calls the engine's binary directly, no CLI needed.

## Using pixi

The same packages install under [pixi](https://pixi.sh) with no plugin. Adding a model pulls the
conda-free `conda-model` CLI into the env, so every verb runs through `pixi run`:

```bash
pixi search 'qwen*'          # quote the wildcard; pixi matches exact names
pixi add qwen2.5-0.5b-gguf
```

```console
$ pixi run conda-model run qwen2.5-0.5b "In one sentence, what is conda?"
Conda is a package manager for Python that allows for the easy installation of
packages and managing dependencies.
```

Other verbs work the same way — `pixi run conda-model fetch` (prefetch for CI) and
`pixi run conda-model gc` (reclaim the weights cache after removing a model while keeping the
runtime installed explicitly).

For an experience closer to the plugin's `conda model <verb>`, add a one-line task alias:

```toml
# pixi.toml
[tasks]
model = "conda-model"   # `pixi run model <verb>` mirrors `conda model <verb>`
```

Discovery stays pixi-native (`pixi search`), and cache GC is manual because pixi runs no uninstall
hook. Full details and the CI `fetch` pattern: [docs/pixi.md](docs/pixi.md).

## Using mamba

mamba shares conda's libmamba solver, so a model installs and gates identically. The `conda model`
plugin verb is conda-specific, but the conda-free `conda-model` CLI works the same under mamba:

```bash
mamba install -c ./channel -c defaults qwen2.5-0.5b-gguf
```

```console
$ conda-model run qwen2.5-0.5b "In one sentence, what is conda?"
Conda is a package manager for Python that allows for the easy installation of
packages and managing dependencies.
```

## Development

The root Pixi workspace is only for contributing to the plugin and runtime. It is separate from the
consumer examples in [docs/pixi.md](docs/pixi.md) and from the generated demo channel.

Create the locked development environment and run its checks with:

```bash
pixi install --locked --environment dev
pixi run --locked --environment dev check
```

The `check` task runs Ruff, formatting, and the focused pytest suite. The individual `lint`, `format`,
`format-check`, and `test` tasks are available in the same environment.

The demo channel remains an ignored build artifact. Build it separately with the Quickstart command
when working on solver or package integration behavior.

## Status

This is a POC; the solver enforcement is real and tested (`python scripts/test_poc.py` runs the assertions),
and live generation works on CPU/Metal. Two things to know precisely:

- **Both hardware gates are live. `__cuda` presence is enforced by the stock solver; the `__gpu_mem`
  VRAM floor is enforced by the plugin at install time.** The VRAM floor is written as a `constrains`
  entry so it stays pixi/mamba-safe (a `constrains` against an absent virtual package is vacuously
  satisfied). Current libmamba honors `constrains`-on-virtual-packages as a no-op at *solve* time, so
  the plugin closes the gap: a post-solve check reads the same declared floor and **refuses a real
  `conda install` before the install plan is even printed** — and under `--dry-run` too — when detected
  VRAM is below it. The rule is
  *reported-and-below → refuse; not reported → proceed*, so pixi/mamba/plugin-absent hosts (where no
  `__gpu_mem` is reported) install unchanged. For CI that builds an artifact on a smaller box than it
  deploys to, `CONDA_OVERRIDE_GPU_MEM=<GiB>` resolves as if more VRAM were present (and
  `CONDA_MODEL_NO_VRAM_GATE=1` bypasses the check). The floor becomes a *declarative* solve-time gate,
  and the plugin check can retire, once a solver honors `constrains`-on-virtual-packages.
- **The GPU success path runs on real NVIDIA hardware, not on the capture host.** Weight fetches are
  pinned to an immutable revision and verified by sha256 on download; the demo channel points at
  Hugging Face.

## Next steps

- **Publish a `model-forge` channel** whose references point at externally hosted (Hugging Face)
  weights — the public, community-facing form of this POC.
- **Publish an `anaconda-models` channel** where Anaconda hosts the weights, for an end-to-end secure
  supply chain (curated, checksum-pinned, reproducible).
- **Write a CEP** proposing a standard weight-fetching mechanism and standard model metadata for conda
  packages, so fetching isn't tied to this project's runtime.
- **Seek adoption in pixi and mamba** so the model-as-dependency pattern is first-class across the
  ecosystem, not conda-only.
- **Retire the CLI dependency.** Once the standard has propagated, future model packages can drop
  their dependency on the `conda-model` CLI and rely on the built-in mechanism.

## Documentation

- **[docs/packages.md](docs/packages.md)** — the package catalog: every engine, model, and consumer app in the channel, and what each demonstrates.
- **[docs/why.md](docs/why.md)** — why make a model a dependency, and what Ollama structurally can't do.
- **[docs/how-it-works.md](docs/how-it-works.md)** — the reference pointer, the solver matching, and the run handoff.
- **[docs/pixi.md](docs/pixi.md)** — running the same packages under pixi and mamba, with no plugin.

The numbered files in [spec/](spec/) (`01_*`–`11_*`, `BACKLOG.md`) are the original research,
design, and evaluation notes kept for the record; the docs above are the readable summary.
