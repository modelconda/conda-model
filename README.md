# conda-model

Install an application, its model, and a compatible inference engine in one conda solve.
On first use, the runtime verifies the weight files against the sizes and SHA-256 digests
in the installed model pointer. VRAM checks apply when the optional plugin reports capacity.

## The idea

A model is never used alone. It needs an inference engine that can load its format, and that
combination only runs on hardware with enough capability (GPU, VRAM). Today those three things —
model, engine, hardware — are matched by hand, out of band, and the failure shows up at runtime.

conda is already a **hardware-aware, multi-language package manager**: it resolves native libraries,
Python, and CUDA together, and it introspects the machine through virtual packages (`__cuda`,
`__osx`, `__archspec`). That makes it well suited to this problem. Models and engines use ordinary
`depends` edges. GPU presence uses `__cuda`. VRAM capacity uses a `__gpu_mem` constraint when the
plugin reports it, with a compatibility check for solvers that do not yet enforce that constraint.
A lockfile identifies the package artifacts. The model pointer identifies the weight files.

This repo is a POC of exactly that: a **channel of models as conda packages**. Each model package
ships a small, versioned pointer rather than the weights themselves. Readers validate the pointer
before fetching and verifying its files on first use. The supported recipe path packages one
end-to-end package set: the plugin, the conda-free runtime, a llama.cpp engine contract, a thin Qwen
0.5B pointer, and `doc-summarizer`. The wider research catalog remains documented in the
[package catalog](docs/packages.md).
The accepted pointer shape is in the [pointer contract](docs/how-it-works.md#2-the-pointer-file).

It is **intentionally backward compatible** — the packages resolve, install, and run on stock conda
with nothing extra. A `conda-model-plugin` *enhances* the experience without being required: it adds
a `__gpu_mem` virtual package (a VRAM-aware hardware gate) and syntactic sugar for interacting with
models (`conda model run`, `search`, `serve`, …).

**Where the weights live is a separate decision.** The package pins a *reference* — a repo, an
immutable revision, and a sha256 — and any HTTPS host can serve the bytes. The same mechanism supports
two supply-chain stories: a public **model-forge** channel whose references point at Hugging Face, or
an Anaconda-hosted **`anaconda-models`** channel where Anaconda hosts the weights end to end.

## Quickstart

The [project documentation](docs/index.md) provides a
[first-application tutorial](docs/tutorials/first-application.md), task-focused
guides, reference, and explanation. Build it locally with
`pixi run --locked --environment docs docs`. Private GitHub Pages hosting requires
the [repository setup](docs/how-to/documentation.md#private-github-pages).

Install native `rattler-build` 0.76.1 before building recipes. On this Apple
Silicon development host, use `brew install rattler-build`. CI installs
the pinned setup-pixi action in an isolated conda-forge tool environment. Set
`RATTLER_BUILD=/opt/homebrew/bin/rattler-build` if an activated environment
shadows the Homebrew executable. The builder does not affect either runtime
ecosystem.

Build the checked-in recipes once (writes `./channel` and installs nothing):

```bash
pixi run --locked --environment package build-channel
```

The same recipe tree also builds a conda-forge variant (`./channel-forge`):

```bash
pixi run --locked --environment package build-forge-channel
```

> The commands below use `-c ./channel -c defaults`; the conda-forge channel is used identically
> with `-c ./channel-forge -c conda-forge`. A shipped product would say `-c model-forge` (or
> `-c conda-model-forge`). Model packages contain metadata pointers. This walkthrough selects Qwen
> 0.5B in GGUF Q4_K_M, whose 491 MB weight file is fetched and verified on first use.

### Conda — with the plugin

The plugin adds the `__gpu_mem` gate and the `conda model` verb. It's a conda package in the channel,
so it installs with plain `conda install` (no pip). The supported plugin host is conda 25.5 or newer
with Python 3.10 or newer. The standalone runtime also requires Python 3.10 or newer but does not
import or depend on conda.

#### 1. Install the plugin into base

```bash
conda install -n base --override-channels -c ./channel -c defaults conda-model-plugin
```

#### 2. Create a working env to install models into

```bash
conda create -n ml -y --override-channels -c defaults python=3.13
conda activate ml
```

#### 3. Discover models in the channel

```console
$ conda model search -c ./channel qwen
Searching channels: ./channel
MODEL PACKAGE  VERSION  BUILD                ENGINE     VRAM  PLATFORMS          LICENSE     DESCRIPTION
qwen2.5-0.5b   1.0.0    gguf_q4km_74a4da8_1125  llama.cpp  -     osx-arm64 (Apple)  Apache-2.0  Thin qwen2.5-0.5b Q4_K_M pointer for llama.cpp
```

The local build emits the model package for the current platform. CI builds the same recipe on
Linux, macOS, and Windows.

#### 4. Install a model

The solver pulls a compatible engine and its runtime in one solve. This example selects GGUF:

```console
$ conda install --override-channels -c ./channel -c defaults "qwen2.5-0.5b[build=gguf_*]"
The following NEW packages will be INSTALLED:
  qwen2.5-0.5b     channel::qwen2.5-0.5b-1.0.0-gguf_q4km_74a4da8_1125
  llamacpp-engine  channel::llamacpp-engine-0.3.0
  llama.cpp        pkgs/main::llama.cpp-0.6.0-...
```

Build numbers prefer GGUF on every subdir; MLX and GPTQ are selected explicitly. The pinned
llama.cpp 0.6.0 is available in `current_repodata.json`, so the GGUF default resolves without
a full-index retry. Select MLX explicitly with
`conda install "qwen2.5-0.5b[build=mlx_*]"`, or select a specific format and quantization with a build
bracket, such as `conda install "qwen2.5-0.5b[build=gguf_q80_*]"`.

On Apple Silicon the classic solver weighs tracked features before build numbers, and MLX's NumPy
dependency pulls in the `nomkl` feature — so a bare classic solve can pick MLX over the higher GGUF
tier. Use libmamba, full repodata, or an explicit build glob when the format matters. The same
applies to `laya-en-421m`: its default interim `laya_f16` build needs PyTorch, whose NumPy pulls in
`nomkl`, so a bare classic solve can pick a GGUF build instead. Full repodata does not change that;
use libmamba or `conda install "laya-en-421m[build=laya_*]"`.

##### Layer streaming with AirLLM: `[build=safetensors_*]`

The unquantized `safetensors_bf16_*` builds run on `airllm-engine`, which streams one decoder layer
at a time from disk. Their `__gpu_mem` floor is per layer, so a model refused as GGUF on a small GPU
still installs:

```console
$ CONDA_OVERRIDE_GPU_MEM=4 conda install --dry-run -c ./channel -c defaults "llama-3.3-70b[build=gguf_*]"
CondaModelMemoryError: refusing to install ... llama-3.3-70b needs __gpu_mem >=48 GiB
$ CONDA_OVERRIDE_GPU_MEM=4 conda install -c ./channel -c defaults "llama-3.3-70b[build=safetensors_*]"
  llama-3.3-70b        channel::llama-3.3-70b-1.0.0-safetensors_bf16_16db48c_118
  airllm-engine        channel::airllm-engine-0.1.0-h11
  conda-model-airllm   channel::conda-model-airllm-0.1.0-py_11
  airllm               channel::airllm-4.0.0-py_1
  pytorch              pkgs/main::pytorch-...
```

`airllm-engine` is the dependency bundle (torch, plus `mlx` on macOS); the AirLLM code itself is
the `conda-model-airllm` adapter it pulls in, so environments without an AirLLM model, and conda
`base`, carry none of it.

The safetensors builds are explicit-only (a bare install still picks GGUF), `run`-only (per-token
time is roughly model bytes ÷ disk bandwidth), and published for `linux-64` (both models) and
`osx-arm64` (`llama-3.3-70b` only; AirLLM's macOS path is Llama-only MLX). The first
`conda model run` splits the checkpoint into layer shards in the shared cache, which needs free
disk space of about the model size again; later runs reuse the split.

For a model small enough to actually run on a laptop, `tinyllama-1.1b` is safetensors-only and
published for `linux-64` and `osx-arm64`:

```console
$ conda install -c ./channel -c defaults tinyllama-1.1b
$ conda model run tinyllama-1.1b "Name three colors."
```

It needs about 2.2 GB of weights, about 2.2 GB for the one-time layer split, and about 3 GB for
the env (torch, mlx, transformers).

AirLLM streams every layer from disk for every token, so `run` reports progress on one status line
on stderr, redrawn in place on a terminal. The line covers every phase: verifying weights (only
when a file is actually hashed), starting AirLLM (the torch import), the one-time split, loading,
and generation. Only the `✓` summaries stay on screen, and stdout carries only the answer:

```console
⠋ tinyllama-1.1b  verifying weights   ▰▰▰▰▰▱▱▱▱▱  1.1/2.2 GB
⠙ tinyllama-1.1b  starting AirLLM…    3s
⠼ tinyllama-1.1b  splitting layers    ▰▰▰▰▰▰▱▱▱▱  14/25 · one-time · 6s
✓ tinyllama-1.1b  split 25 layers in 8s · one-time
⠹ tinyllama-1.1b  loading model…      12s
⠸ tinyllama-1.1b  token 8             ▰▰▰▰▰▰▱▱▱▱  layer 14/22 · 2.2 s/tok · 15s
✓ tinyllama-1.1b  22 tokens in 49s · 2.2 s/tok
```

Off a terminal, only the `✓` summary lines print. Colour is used only on a terminal, and never when
`NO_COLOR` is set or `TERM=dumb`. Repeat runs skip re-hashing unchanged weights by using
verification stamps (see [how it works](docs/how-it-works.md#verification-stamps)). `conda model
fetch` / `cm fetch` always re-hash in full. Pass `--verbose` (`conda model run --verbose …`, `cm run
--verbose …`) or set `CONDA_MODEL_VERBOSE=1` for AirLLM's raw output (its load messages and a
progress bar per token) with no status line.

##### Decisions: `conda model decide`

`laya-en-421m` is a **decision** model: it reads a state and answers typed questions with calibrated
probabilities in one forward pass, generating nothing. Its default build, on both channels, runs on
the interim `laya-engine` (Laya's reference runtime) on CPU, MPS or CUDA, on every platform:

```console
$ conda install --override-channels -c ./channel -c defaults laya-en-421m
  laya-en-421m      channel::laya-en-421m-1.0.0-laya_f16_891102d_1112
  laya-engine       channel::laya-engine-0.1.0-h11
  conda-model-laya  channel::conda-model-laya-0.1.0-py_9
  laya              channel::laya-0.3.23-py_2
  pytorch           pkgs/main::pytorch-...
$ conda model decide laya-en-421m "Customer: I was charged twice and nobody answers the phone." \
    --choice department=billing,technical,shipping --score urgency=low,medium,high
✓ laya-en-421m  2 questions answered in 6s
QUESTION    ANSWER              CONFIDENCE  PROBABILITIES
department  billing             0.98        billing=0.98 shipping=0.01 technical=0.00
urgency     low (score 0.60)    0.60        low=0.60 medium=0.20 high=0.20
```

Questions are `--choice ID=a,b,c`, `--score ID=low,…,high`, and `--noul ID="statement"` (true or
false?), each repeatable. `--ask ID="…"` sets instructions, `--questions FILE` takes a full systemone
`questions` object, and `--json` prints the raw response. The state can be text, `@file`, or `-`.
`conda model serve laya-en-421m` exposes the same model as the `POST /v1/systemone`
endpoint (plus `/v1/systemone/batch` and `/health`). Under pixi, `cm decide` and `cm serve` work
the same way.

###### GGUF on llama.cpp (main channel)

On the main channel `laya-en-421m` also has GGUF builds (`gguf_q80_*`, `gguf_bf16_*`), answered by
llama.cpp 0.6.0's own `llama-server`. They matched the interim build on a fixed probe set
(`scripts/parity.py`), but they are opt-in: select them with `--engine llamacpp` or
`[build=gguf_*]`. `decide` starts a `llama-server` for one request and stops it again:

```console
$ conda install --override-channels -c ./channel -c defaults "laya-en-421m[build=gguf_*]"
  laya-en-421m      channel::laya-en-421m-1.0.0-gguf_q80_c06528c_112
  llamacpp-engine   channel::llamacpp-engine-0.3.0-h18
  llama.cpp         pkgs/main::llama.cpp-0.6.0-...
$ conda model decide laya-en-421m "Customer: I was charged twice for my order and nobody answers the phone." \
    --choice department=billing,technical,shipping --score "urgency=can wait,this week,today,right now"
✓ laya-en-421m  2 questions answered in 1s
QUESTION    ANSWER                  CONFIDENCE  PROBABILITIES
department  billing                 0.97        billing=0.98 shipping=0.01 technical=0.00
urgency     right now (score 2.52)  0.52        can wait=0.02 this week=0.06 today=0.30 right now=0.62
```

Native llama-server flags go after `--`. `conda model serve laya-en-421m` on a GGUF build runs the
same server in the foreground, so the endpoint is llama.cpp's own:

```console
$ conda model serve laya-en-421m --port 8080
$ curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
    "state": "Customer: I was charged twice for my order.",
    "questions": {"department": {"type": "choice", "instructions": "Which team?",
                                 "criteria": {"billing": null, "technical": null, "shipping": null}}}}'
```

That endpoint takes llama-server's request shape, which is narrower than Laya's app. That is why
the GGUF builds are not the default yet:

- Choice `criteria` must be an object of label → description; Laya also takes a list of labels.
- Noul `criteria` keys must be exactly `"true"` and `"false"`; other spellings are ignored.
- Score questions take 2–10 levels.
- There is no `/v1/systemone/batch`, and no `option_order` or `labels` fields.

`conda model decide` normalizes the first two before it sends a request, and refuses (on every
engine) noul keys that differ only in case, such as `true` and `TRUE`. The same verbs work for
the other GGUF decision models (`julia-1`, `kev-0.8b`, `kev-4b`, `lev`). All GGUF decision builds
are main-channel only: conda-forge's `llama.cpp` predates `/v1/systemone`.

##### Image generation: `text-to-image`

`z-image-turbo` (Tongyi-MAI Z-Image-Turbo, 6B, Apache-2.0) is a **text-to-image** model. It runs
on `diffusers-engine`: the stock `diffusers` and `pytorch` from the channel's own ecosystem, driven
by the `conda-model-diffusers` adapter. The engine has a CUDA build and a CPU/MPS build. The CUDA
build requires CUDA 12+ and has a higher build number, but classic can select the CPU engine even
when CUDA is reported. To require CUDA, include `'diffusers-engine[build=h_cuda_*]'` in the install
command and verify the resolved engine and PyTorch builds. The model is published for `linux-64`,
`win-64` (CUDA) and `osx-arm64` (MPS), with a `__gpu_mem` floor of 16 GiB (24 GiB on macOS, where
Metal reports about three quarters of unified memory):

```console
$ conda install --override-channels -c ./channel -c defaults z-image-turbo 'diffusers-engine[build=h_cuda_*]'
  z-image-turbo           channel::z-image-turbo-1.0.0-diffusers_f32_328a91d_1106
  diffusers-engine        channel::diffusers-engine-0.1.0-h_cuda_6
  conda-model-diffusers   channel::conda-model-diffusers-0.1.0-py_6
  diffusers               pkgs/main::diffusers-0.39.0-...
  pytorch                 pkgs/main::pytorch-...-gpu_cuda...
$ conda model run z-image-turbo "a red fox in fresh snow, golden hour" -o fox.png -- --seed 7
conda model: seed 7
✓ z-image-turbo  image written in …
/home/me/fox.png
```

`run` writes one PNG and prints only its path on stdout. Without `-o` the file is
`./<model>-<UTC time>-<seed>.png`. The model's defaults (9 steps, no guidance, 1024×1024) live in its
pointer; `-- --seed N --steps N --width W --height H --guidance G --negative-prompt TEXT` override
them. On an accelerator, model CPU offload is enabled by default; if it cannot be enabled, the run
stops and reports the failure. Pass `--no-offload` after `--` to keep the whole pipeline on the GPU
(faster, more memory). The PNG records the prompt, seed and settings. The first run downloads and
verifies about 33 GB of weights. There is no `chat` or `serve` for image models; under pixi the same
command is `cm run`.

##### Optional sugar: `conda model install`

`conda model install` is **pure client-side sugar** over the same packages — it translates
`--format`/`--engine`/`--quant` into the build-string MatchSpec and hands it to stock `conda
install` (no repodata changes, resolves to the exact builds above):

| Command | Resolves to |
|---|---|
| `conda model install qwen2.5-0.5b` | the platform default build |
| `conda model install qwen2.5-0.5b --format gguf` | `qwen2.5-0.5b[build=gguf_*]` |
| `conda model install qwen2.5-0.5b --format gguf --quant q8_0` | `qwen2.5-0.5b[build=gguf_q80_*]` |
| `conda model install qwen2.5-0.5b --engine mlx` | `qwen2.5-0.5b[build=mlx_*]` |
| `conda model install qwen2.5-7b --engine vllm` | `qwen2.5-7b[build=gptq_*]` (refuses off a CUDA box) |
| `conda model install llama-3.3-70b --engine airllm` | `llama-3.3-70b[build=safetensors_*]` |
| `conda model install laya-en-421m --engine llamacpp` | `laya-en-421m[build=gguf_*]` (main channel) |
| `conda model install laya-en-421m --engine laya` | `laya-en-421m[build=laya_*]` |
| `conda model install z-image-turbo --engine diffusers` | `z-image-turbo[build=diffusers_*]` |

The vLLM/GPTQ packages require Linux x86-64, Python 3.11 or 3.12, and compatible CUDA hardware.
NVIDIA execution remains unverified.

Conda channel, networking, solver, and output options are supported directly:

```bash
conda model install qwen2.5-0.5b --format gguf -c ./channel -c defaults -y
conda model install qwen2.5-0.5b --engine mlx --dry-run --json
conda model install qwen2.5-0.5b --offline --solver classic
```

Exactly one model is accepted. `--format` or `--engine` also pins the environment-wide
`model-format` mutex. Bare installs can mix formats when their runtime dependencies are compatible.
An incompatible format and engine produces a conda argument error.
`-n/--name` and `-p/--prefix` select the target environment and are mutually exclusive.
Use `conda install` directly for options beyond those listed by `conda model install --help`.
The install command does not accept an additional `--` passthrough.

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

### Conda — without the plugin

Because the approach is backward compatible, everything installs and runs on stock conda. You lose
the `conda model` sugar and the `__gpu_mem` gate. Discovery uses stock `conda search`, and the
manager-neutral `cm` command from `conda-model-runtime` drives the models:

```bash
conda create -n ml -y --override-channels -c defaults python=3.13
conda activate ml

conda search --override-channels -c ./channel -c defaults 'qwen*'    # stock discovery
conda install --override-channels -c ./channel -c defaults qwen2.5-0.5b
```

```console
$ cm run qwen2.5-0.5b "In one sentence, what is conda?"
Conda is a package manager for Python that allows for the easy installation of
packages and managing dependencies.
```

Hardware constraints remain ordinary package metadata without the plugin. The plugin adds only the
`__gpu_mem` capacity fact and compatibility check. The canonical Qwen package declares no VRAM floor
because it can run on CPU.

## Serve several models

Use llama-swap to route between separate engine servers, or llama.cpp's router for compatible
llama.cpp models. The `model-swap` reference implementation generates a llama-swap configuration
from installed models; it is one example integration, not a required interface. A model-less
`conda model serve` hand-off to the llama.cpp router is proposed but not implemented ([#83](https://github.com/modelconda/conda-model/issues/83)).
See [serve many models](docs/how-to/serve-many-models.md) for the available example and its limitations.

## Standalone doc-summarizer executable

The canonical `doc-summarizer` application can also be delivered as one executable. The embedded
artifact contains its locked Python, conda-model runtime, model pointer, and llama.cpp packages. It
creates a managed user-data prefix on first use, then delegates directly to the packaged
`doc-summarizer` command.

The [standalone application workflow](.github/workflows/standalone.yml) builds the Apple Silicon
artifact with conda-ship's GitHub Action. The action and released build tools are both pinned to
0.9.1. It verifies the release attestations and checksums before embedding the source environment,
then the workflow stops its temporary package server, verifies the generated checksums and ad hoc
macOS code signature, and proves a clean offline bootstrap. Developer ID signing and notarization
remain release work.

Download the workflow artifact, extract its tar archive, and run the executable without Pixi or
conda. The tar archive preserves the executable bit that GitHub artifact downloads otherwise lose:

```bash
tar -xf doc-summarizer-aarch64-apple-darwin.tar
./doc-summarizer-aarch64-apple-darwin \
  "Conda manages packages and their dependencies."
```

This first form is a thin-model executable. Its initial bootstrap needs no package server, but its
first summary downloads and verifies the pinned 491 MB GGUF. Later summaries reuse that verified
file. The existing four-platform inference workflow runs the installed application with real
weights. After downloading the standalone artifact, the same cold and warm check can be repeated
locally with:

```bash
pixi run --locked --environment package python scripts/test_standalone.py \
  --executable ./doc-summarizer-aarch64-apple-darwin \
  --with-model
```

The companion [workflow with model weights](.github/workflows/standalone-offline.yml) adds the
optional `qwen2.5-0.5b-weights` package to a second source environment. The current Apple
Silicon executable is about 518 MB and contains the exact 491,400,032-byte GGUF. Its test stops the
temporary package server, replaces the pointer URL with an unreachable address, and completes the
first inference without network access:

```bash
tar -xf doc-summarizer-offline-aarch64-apple-darwin.tar
./doc-summarizer-offline-aarch64-apple-darwin \
  "Conda manages packages and their dependencies."
```

The two workflows share one build implementation and both call the official conda-ship action pinned
to 0.9.1. Their short-lived GitHub artifacts are for POC review, not release. Do not publish the
embedded repository packages until [#7](https://github.com/modelconda/conda-model/issues/7)
adds the project license. Developer ID signing and notarization are also still required for a macOS
release.

Deleting the executable does not delete its managed prefix or downloaded model data. The default
macOS locations are `~/Library/Application Support/conda/conda-model-doc-summarizer` and the
separate `conda-model-doc-summarizer-offline` directory. Removing the applicable product directory
deletes its installed model. For the offline executable, Rattler can also retain the weight package
in its shared package cache outside that directory. conda-ship 0.9.1 has no uninstall command that
cleans both locations. This remains a blocker for presenting the artifact as a self-cleaning app.

## Using pixi

The same packages install under [pixi](https://pixi.sh) with no plugin. Adding a model pulls the
manager-neutral `cm` command into the environment, so every verb runs through `pixi run`:

```bash
pixi search 'qwen*'          # quote the wildcard; pixi matches exact names
pixi add qwen2.5-0.5b
```

```console
$ pixi run cm run qwen2.5-0.5b "In one sentence, what is conda?"
Conda is a package manager for Python that allows for the easy installation of
packages and managing dependencies.
```

Other verbs work the same way — `pixi run cm fetch` (prefetch for CI) and
`pixi run cm gc` (reclaim the weights cache after removing a model while keeping the
runtime installed explicitly).

For an experience closer to the plugin's `conda model <verb>`, add a one-line task alias:

```toml
# pixi.toml
[tasks]
model = "cm"   # `pixi run model <verb>` mirrors `conda model <verb>`
```

Discovery stays pixi-native (`pixi search`), and cache GC is manual because pixi runs no uninstall
hook. Full details and the CI `fetch` pattern: [docs/pixi.md](docs/pixi.md).

## Using mamba

Mamba preserves the package, platform, and native `__cuda` constraints. It does not load the conda
plugin or publish `__gpu_mem`, so the plugin-only VRAM capacity gate is absent. The manager-neutral
`cm` command works the same under mamba:

```bash
mamba install --override-channels -c ./channel -c defaults qwen2.5-0.5b
```

```console
$ cm run qwen2.5-0.5b "In one sentence, what is conda?"
Conda is a package manager for Python that allows for the easy installation of
packages and managing dependencies.
```

## Development

The root Pixi workspace has separate development and package environments. The package environment
uses native `rattler-build` 0.76.1 and has no editable plugin or runtime installs, so recipe tests
cannot use source-tree packages by accident.

Create the locked development environment and run its checks with:

```bash
pixi install --locked --environment dev
pixi run --locked --environment dev check
```

The `check` task runs Ruff, formatting, and the focused pytest suite. The individual `lint`, `format`,
`format-check`, and `test` tasks are available in the same environment.

Build and exercise the canonical packages with:

```bash
pixi run --locked --environment package test-channel
```

Build and exercise the conda-forge channel the same way:

```bash
pixi run --locked --environment package test-forge-channel
```

The optional 491 MB package-owned model is built only when requested:

```bash
pixi run --locked --environment package build-offline-channel
pixi run --locked --environment package test-offline-channel
```

The local channel remains an ignored build artifact. See
[the package authoring guide](docs/package-authoring.md) for the recipe order and pointer rules.

## Status

This is a POC. CI builds the canonical recipe set once per operating system, then clean-installs
it with Python 3.10 and 3.14 on Linux, macOS, and Windows. The full conda inference flow uses Python
3.13 on `linux-64`, `linux-aarch64`, `win-64`, and `osx-arm64`, with separate MLX execution coverage
on Apple Silicon. The local channel also builds the engine, model, and application roster listed in
[the package catalog](docs/packages.md). Publication and release work remain separate. Two things
to know precisely:

- **Both hardware gates are implemented. `__cuda` presence is enforced by the stock solver. `__gpu_mem`
  capacity is reported by the plugin through NVML on NVIDIA systems and native Metal on Apple
  Silicon.** The VRAM floor is a `constrains` entry. Conda-libmamba-solver 26.7 and newer enforce it
  natively when `__gpu_mem` is present. Solver releases before 26.7 and the classic solver use the
  post-solve compatibility check. The rule is *reported-and-below → refuse, not reported → proceed*.
  Every linked model is checked against its new floor, including same-name updates. For CI that
  resolves for a different host, `CONDA_OVERRIDE_GPU_MEM=<GiB>` supplies that host's capacity.
  `CONDA_MODEL_NO_VRAM_GATE=1` bypasses the compatibility check, but it cannot override a
  solver-native refusal. The current CI matrix has no NVIDIA runner. Unit tests exercise the VRAM
  gate with simulated memory, but live NVML detection, CUDA execution, and vLLM inference are not
  verified. They remain outside the supported release claim until a current NVIDIA run is recorded.
- **The canonical model pointer pins every remote byte.** The Qwen weight uses an immutable revision,
  exact byte size, and SHA-256 digest. Normal package tests do not download it. The opt-in offline
  workflow packages it for the single-executable POC. The thin package still downloads it on first
  use.

## Next steps

- **Publish a `model-forge` channel** whose references point at externally hosted (Hugging Face)
  weights — the public, community-facing form of this POC.
- **Publish an `anaconda-models` channel** where Anaconda hosts the weights, for an end-to-end secure
  supply chain (curated, checksum-pinned, reproducible).
- **Write a CEP** proposing a standard weight-fetching mechanism and standard model metadata for conda
  packages, so fetching isn't tied to this project's runtime.
- **Seek adoption in pixi and mamba** so the model-as-dependency pattern is first-class across the
  ecosystem, not conda-only.
- **Retire the runtime helper.** Once the standard has propagated, future engine packages can drop
  their dependency on `conda-model-runtime` and rely on the built-in mechanism.

## Documentation

- **[docs/packages.md](docs/packages.md)** — the package catalog: every engine, model, and consumer app in the channel, and what each demonstrates.
- **[docs/why.md](docs/why.md)** — why make a model a dependency, and what Ollama structurally can't do.
- **[docs/how-it-works.md](docs/how-it-works.md)** — the reference pointer, the solver matching, and the run handoff.
- **[docs/pixi.md](docs/pixi.md)** — running the same packages under pixi and mamba, with no plugin.
- **[docs/package-authoring.md](docs/package-authoring.md)** — canonical recipes, pointer authoring,
  and local channel builds.

The numbered files in [spec/](spec/) (`01_*`–`11_*`, `BACKLOG.md`) are the original research,
design, and evaluation notes kept for the record; the docs above are the readable summary.
