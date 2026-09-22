# How it works

An inference stack is three ecosystems stapled together: system libraries, a Python (or native)
engine, and model weights. conda-model puts all three in one solver graph so `conda install`
resolves the whole thing — matched to your hardware, refused when it can't run.

There are three moving parts: the **packages** the solver reasons over, the **pointer file** each
model install leaves on disk, and the **run verb** that turns a model name into a running process.

## 1. The packages, and the matching

Everything is an ordinary conda package. There is no `conda model` logic in the solve at all — it's
the stock libmamba solver reading normal metadata.

- **Model packages** (`qwen2.5-0.5b`, `qwen2.5-7b`, …) are bare-named; the weight `format`/`quant`
  are build-string variants (`{format}_{quant}_{hash}_{build_number}`) selected by MatchSpec. They carry no weights
  — just a small pointer file (see below) and `depends` edges to a compatible engine.
- **Engine packages** (`llamacpp-engine`, `vllm-engine`, `mlx-engine`, `whispercpp-engine`,
  `onnx-engine`) depend on the real runtime (`llama.cpp`, `vllm`, …) and declare their hardware
  needs.
- **Tool packages** (`doc-summarizer`) list a model in their own `run` dependencies.

Two kinds of constraint make the match trustworthy:

**Format → engine.** Each model build depends on an engine that can load its format. GGUF
builds require `llamacpp-engine`, GPTQ builds require `vllm-engine`, and MLX builds require
`mlx-engine`. These dependencies do not exclude an unrelated model using another engine.

Different-format models can share an environment when their runtime dependencies are compatible.
The optional `model-format` package enforces one format across the environment when explicitly
installed or required by an application. `conda model install --format` and `--engine` also install
that mutex. A direct build selection such as `qwen2.5-7b[build=gptq_*]` selects that model's
representation without adding the mutex.

The pointer's `task` selects the runtime operation after installation. GGUF text and vision models
use llama.cpp, while the Whisper `ggml` model uses whisper.cpp. Current defaults builds of
whisper.cpp conflict with llama.cpp, so those engines require separate environments even without
the format mutex.

**Hardware → virtual packages (`__cuda`, `__gpu_mem`).** conda already introspects hardware as
virtual packages. A CUDA-only engine depends on `__cuda`, so on a box without an NVIDIA GPU it's
refused before install. Native conda has no *memory* virtual package, so the plugin adds one:
`__gpu_mem` reports addressable VRAM (NVML on NVIDIA, Metal's `recommendedMaxWorkingSetSize` on Apple
Silicon) as a solvable fact.

Be honest about `__gpu_mem`: it's a coarse floor, not a fit model. Real headroom depends on quant,
context length, and KV-cache size, none of which a single `>=N` captures. It reliably catches the
gross mismatch ("40 GB-class stack on an 8 GB card"); it is not a right-sizing tool.

### You pick the engine; the solver only refuses

The tempting move is to let conda auto-select an engine per host (laptop → llama.cpp, GPU box →
vLLM). That was built and then **removed**, because it's unsound: llama.cpp runs on GPUs too, so on
capable hardware *both* builds are satisfiable and the solver's tiebreak is arbitrary — it would
silently override an engine you chose deliberately.

So format/engine is **chosen explicitly by the user** — a build-string variant selected by MatchSpec
(`[build=gguf_*]` → llama.cpp, `[build=gptq_*]` → vLLM, `[build=mlx_*]` → MLX, `[build=onnx_*]` →
ONNX). Build numbers prefer the platform default among available candidates. Classic minimizes
tracked features first. MLX's NumPy dependency pulls in BLAS with the `nomkl` feature, so classic
can prefer GGUF on Apple Silicon. The pinned llama.cpp 0.3.0.10760 is included in
`current_repodata.json`. Full repodata does not override that feature preference. Hardware virtual
packages do exactly one job:
**refuse** a pick the machine can't run. They never *choose*. You get the engine you asked for, or a
clear refusal, never a silent substitution.

## 2. The pointer file

A model install leaves exactly two kinds of thing on disk: the pointer, and (after first use) the
weights. No daemon, no background process, no runtime state.

```console
$ cat $CONDA_PREFIX/share/conda-model/qwen2.5-0.5b/conda-model.json
{
  "schema_version": 2,
  "model_id": "qwen2.5-0.5b",
  "format": "gguf",
  "quant": "q4_k_m",
  "engine": "llamacpp-engine",
  "task": "text-generation",
  "license": "Apache-2.0",
  "source_revision": "9217f5db79a29953eb74d5343926648285ec7e67",
  "weights_subpath": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
  "files": [
    {
      "filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
      "source_url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf",
      "source_sha256": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
      "size_bytes": 491400032
    }
  ]
}
```

Two things about that pointer are what make "same lockfile → same weights" hold:

- **`source_revision` is an immutable commit**, never a mutable branch. The default tag can advance
  upstream without changing what this package fetches.
- **Every file carries a `source_sha256`.** The fetch streams the bytes, hashes them, and discards
  the download on any mismatch — nothing unverified is ever linked into the env. Multi-file models
  (MLX, GPTQ, vision) pin *every* file this way, weights and tokenizer/config alike.

The package ships the pointer as ordinary content; the weights are **not** in the package. They
materialize lazily on first use (or eagerly with `fetch`), stream into a content-addressed cache
shared across environments, and hardlink into the env. Uninstall removes the pointer; the automatic
GC reclaims cache blobs no environment references anymore.

### Version 2 contract

Runtime and plugin readers accept `schema_version: 2` only. They require `model_id`, `format`,
`quant`, `engine`, `task`, `license`, `source_revision`, `weights_subpath`, and `files`. Unknown keys
are retained so compatible metadata can be added without changing the schema.

For remotely fetched files, `source_revision` is an immutable 40-character commit, `source_url` is
HTTPS, `size_bytes` is a positive integer, and `filename` is one relative path component. Every file
requires a lowercase SHA-256 digest.

A single-file model sets `weights_subpath` to its declared filename. Multi-file directory models and
solve-only pointers use an empty value. Solve-only pointers also use `files: []`. Readers reject an
unsupported schema or invalid path before starting network activity or writing model data.

Changing the meaning of an existing field requires a new schema version. Package generation must use
the runtime validator, and readers must support a new version before packages begin emitting it.
This validator is the first supported definition of version 2. Earlier hand-built PoC artifacts were
never a published contract and must be rebuilt against it.

### Materialization and failures

Explicit `fetch`, `run`, `chat`, and `serve` operations are strict. They succeed only after every
declared file exists as a regular file and matches its declared size and SHA-256 digest. Existing
environment files and shared cache entries are checked before use. A failed download, integrity
check, or filesystem operation prints one diagnostic to stderr and exits with status 1. Invocation
errors exit with status 2. Engine exit codes are forwarded after materialization succeeds.

The pre-transaction download is only an optimization. Its failures do not abort package
installation. The next explicit fetch or run retries and reports the failure.

Downloads use unique staging files and are published atomically. Concurrent downloads of the same
digest converge on one verified cache entry. Completed files from a partial multi-file download stay
in place for the next retry, but the model is never launched until every file verifies. A small
per-file ownership receipt lets cleanup recognize runtime-created copies when the cache is on another
filesystem and hardlinking is unavailable. Installed package records take precedence over those
receipts and cache hardlinks: cleanup preserves a path tracked in `conda-meta` and discards any stale
runtime receipt. If package ownership metadata cannot be read safely, environment cleanup retains the
file instead of guessing.

Cache cleanup removes only unreferenced digest-named files from a cache carrying the conda-model
ownership marker. An unmarked nonempty cache override is not adopted or cleaned. `conda model list`
and `info` avoid hashing multi-gigabyte files. Their `present` status means every declared file is a
regular file of the expected size. Explicit fetch and launch operations perform the full digest
check. An explicit `CONDA_MODEL_CACHE` may be shared by unrelated roots, so automatic cleanup never
deletes its cache blobs. The user who configured that location manages its retention.

## 3. The run verb — orchestration, not inference

conda-model does not reimplement inference. Generation is the engine's own binary (`llama-run`,
`mlx_lm`, `whisper.cpp`, …). The one gap is that those binaries want a weights *path*, not a model
*name*. `conda model run` closes exactly that gap:

1. read the `conda-model.json` pointer for the named model,
2. make sure the weights are present (lazy fetch if not),
3. dispatch on the pointer's `engine`,
4. hand off to that engine's binary with the resolved path.

It loads in `base`, so it needs no `conda activate`. The verbs:

| verb    | does                                                        |
|---------|-------------------------------------------------------------|
| `run`   | one-shot inference                                          |
| `chat`  | interactive REPL (text-generation engines)                  |
| `serve` | foreground OpenAI-compatible HTTP endpoint (text-gen only)  |
| `list`  | installed model names (which differ from package names)     |
| `info`  | pretty-print the pointer                                    |
| `fetch` | prefetch + verify weights now (all installed, or named)     |
| `search`| discover installable models in the configured channels     |

`serve` is deliberately text-generation only. Supported speech and vision tasks are runnable through
`run` and return an honest "no serve path" message rather than a fake endpoint.

The supported command matrix is explicit:

| task                   | engine                  | `run` | `chat` | `serve` |
|------------------------|-------------------------|-------|--------|---------|
| text-generation        | `llamacpp-engine`       | yes   | yes    | yes     |
| text-generation        | `mlx-engine`            | yes   | yes    | yes     |
| text-generation        | `vllm-engine`           | yes   | no     | yes     |
| speech-to-text         | `whispercpp-engine`     | yes   | no     | no      |
| image-text-to-text     | `llamacpp-engine`       | yes   | no     | no      |
| embedding              | `llamacpp-engine`       | no    | no     | no      |
| text-generation        | `onnx-engine`           | no    | no     | no      |

Embedding and ONNX packages are solve-only in this POC. An unlisted task and engine pair is refused
without materializing weights or selecting a replacement engine.

**None of this is required to use a model.** `doc-summarizer` reads the same pointer and calls
`llama-run` by absolute path on **stock conda, with no plugin** — the run verb is a convenience for
running by name, not a dependency of the design.

## Where the code lives, and the plugin/runtime split

The dispatch logic lives in a conda-free package, `conda-model-runtime`
(`runtime/conda_model_runtime/`), so it can't drift between conda and pixi:

- `dispatch.py` — the single source of truth for engine → argv hand-off.
- `ensure.py` — lazy, idempotent weight materialization (check-first).
- `fetch.py` — streaming download + sha256 verify + atomic move.
- `paths.py` — resolves the shared cache and env-local weight paths.
- `exceptions.py` — public pointer and materialization errors.
- `gc.py` — ownership-checked cache cleanup.
- `cli.py` / `bin/cm` — the manager-neutral front end, activation-independent.

The plugin (`plugin/conda_model_plugin/`) supports conda 25.5 or newer and Python 3.10 or newer. Its
entry-point keeps conda-model implementation imports inside hook functions and actions. Each hook
loads its public payload from `conda.plugins.types` and imports only the implementation it needs:

- `conda_virtual_packages` → `CondaVirtualPackage` → exports `__gpu_mem` (`gpu_mem.py`).
- `conda_post_solves` → `CondaPostSolve` → compatibility VRAM refusal (`vram_gate.py`).
- `conda_subcommands` → `CondaSubcommand` → the `conda model` verb (`subcommand.py`).
- `conda_pre_transaction_actions` → `CondaPreTransactionAction` → optional prefetch (`prefetch.py`).
- `conda_post_commands` → `CondaPostCommand` → automatic cache GC (`gc.py`).

`__gpu_mem` comes from NVML on NVIDIA systems and native Metal on Apple Silicon. If neither detector
reports a value, the virtual package is absent and the compatibility gate proceeds. When it is
present, conda-libmamba-solver 26.7 and newer enforce model constraints natively. Solver releases
before 26.7 and the classic solver use the post-solve compatibility check. Every linked model is
checked against its new floor, including same-name updates.

Dispatch always uses the pointer's explicit `engine`. It never chooses a replacement. Non-text `run`
paths require a supported task and engine pair. `serve` accepts text-generation pointers only.

Every engine package depends on `conda-model-runtime`, so the dispatch code is always importable
whether or not the plugin is installed. That's what lets the exact same packages run under
[pixi with no plugin](pixi.md).
