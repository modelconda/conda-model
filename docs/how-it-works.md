# How it works

This page describes how conda-model works in detail, behind
[your first model](https://modelconda.github.io/tutorials/first-model/) and
[your first application](https://modelconda.github.io/examples/tutorials/first-application/). For a
visual overview, start with [architecture](https://modelconda.github.io/explanation/architecture/).

Running a model needs system libraries, a Python or native engine, and the model weights.
conda-model puts all three in one solver graph, so `conda install` resolves the whole stack. The
declared engine and platform requirements reject combinations that can't work. Checking GPU memory
capacity needs the plugin, which reports it.

The sections below cover the packages the solver works with, the pointer file each model install
leaves on disk, and the run verb that turns a model name into a running process.

## 1. The packages, and the matching

Everything is an ordinary conda package. The solve contains no `conda model` logic. The stock
libmamba solver reads ordinary package metadata.

- Model packages (`qwen2.5-0.5b`, `qwen2.5-7b`, …) are named after the model alone. The weight
  format and quantization are build-string variants (`{format}_{quant}_{hash}_{build_number}`),
  selected with a MatchSpec. Each build carries a small pointer file (see below) and depends on a
  compatible engine. It doesn't contain the weights.
- Engine packages (`llamacpp-engine`, `vllm-engine`, `mlx-engine`, `airllm-engine`,
  `whispercpp-engine`, `onnx-engine`, `diffusers-engine`) depend on the actual runtime (`llama.cpp`,
  `vllm`, `airllm`, `diffusers`, …) and declare their hardware needs.
- Application packages such as `doc-summarizer` list a model in their own `run` dependencies.

Two kinds of constraint decide what can be installed together.

### Format and engine

Each model build depends on an engine that can load its format. GGUF builds require
`llamacpp-engine`, GPTQ builds require `vllm-engine`, MLX builds require `mlx-engine`, unquantized
`safetensors` builds require `airllm-engine`, and `diffusers` pipelines require `diffusers-engine`.
These dependencies don't exclude an unrelated model that uses another engine.

Different-format models can share an environment when their runtime dependencies are compatible.
The optional `model-format` package enforces one format across the environment when explicitly
installed or required by an application. `conda model install --format` and `--engine` also install
that mutex. A direct build selection such as `qwen2.5-7b[build=gptq_*]` selects that model's
representation without adding the mutex.

The pointer's `task` decides what runs after installation. GGUF text and vision models use
llama.cpp, and the Whisper `ggml` model uses whisper.cpp. On the main channel, whisper.cpp 1.9.5
build 0 links the same shared `libllama` as llama.cpp 0.6.0, so Whisper and llama.cpp models can
share an environment. A solve with only Whisper picks the newer build 1, which links `libllama`
0.9.0. When a llama.cpp model is in the same solve, the solver picks build 0 instead. conda-forge's
whisper.cpp (1.9.3) still bundles its own ggml and excludes llama.cpp, so on the forge channel the
two engines need separate environments, even without the format mutex.

### Hardware and virtual packages

conda already reports hardware as virtual packages such as `__cuda`. A CUDA-only engine depends on
`__cuda`, so on a machine without an NVIDIA GPU it's refused before anything is installed. conda has
no virtual package for GPU memory, so the plugin adds `__gpu_mem`. It reports the GPU memory a
process can use (from NVML on NVIDIA, and from Metal's `recommendedMaxWorkingSetSize` on Apple
Silicon) as a fact the solver can check.

`__gpu_mem` is a rough floor and can't predict whether a model fits. The real headroom depends on
the quantization, the context length, and the KV-cache size, and a single `>=N` captures none of
them. It does catch large mismatches, such as a 40 GB stack on an 8 GB card, when the capacity is
reported and the check completes. It isn't a sizing tool. If the capacity isn't reported, or the
compatibility check fails internally, the installation isn't blocked. The draft `__gpu_mem` CEP
defines how the virtual package works across clients.

For AirLLM builds, `__gpu_mem` means something different: a floor per layer. AirLLM streams
one decoder layer at a time from disk, so `llama-3.3-70b[build=safetensors_*]` declares
`__gpu_mem >=4` while its GGUF build declares `>=48`. On a 4 GB GPU the GGUF build is refused and
the safetensors build installs. The real limits then move off the solver: free disk space (the
checkpoint plus a same-sized layer split), host RAM, and disk bandwidth. Per-token time is roughly
model bytes ÷ disk bandwidth, which is why AirLLM only supports `run`. The `conda-model-airllm`
adapter condenses its output into one status line on stderr, and draws it before it imports torch so
the import, which takes several seconds, shows up too
(`⠸ tinyllama-1.1b  token 8  ▰▰▰▰▰▰▱▱▱▱  layer 14/22 · 2.2 s/tok · 15s`), followed by a `✓`
summary. `--verbose` or `CONDA_MODEL_VERBOSE=1` shows AirLLM's own progress for each token instead.

### You pick the engine, and the solver only refuses

conda-model once let conda pick an engine for each machine (llama.cpp on a laptop, vLLM on a GPU
server), and that was removed. llama.cpp also runs on GPUs, so on capable hardware both builds can
be installed and the solver's choice between them is arbitrary. It could quietly override an engine
someone chose on purpose.

You choose the format, and with it the engine, through a build-string variant in a MatchSpec
(`[build=gguf_*]` → llama.cpp, `[build=gptq_*]` → vLLM, `[build=mlx_*]` → MLX,
`[build=safetensors_*]` → AirLLM, `[build=onnx_*]` → ONNX). Build numbers make `gguf_q4km_*` the
default on every platform, and MLX, GPTQ, and safetensors builds are only installed when you ask for
them. The pinned llama.cpp 0.6.0 is included in `current_repodata.json`. Hardware virtual packages
only refuse a choice the machine can't run, and never make the choice. You get the engine you asked
for or a clear refusal, never a silent substitute.

## 2. The pointer file

A model install leaves two things on disk: the pointer, and, after the first use, the weights. There's
no daemon, background process, or runtime state.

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

Two properties of the pointer make the same lock file give the same weights:

- `source_revision` is an immutable commit, never a branch, so the upstream default can move on
  without changing what this package downloads.
- Every file has a `source_sha256`. The download is hashed as it streams in and discarded if the
  digest doesn't match, so nothing unverified is linked into the environment. Models with several
  files (MLX, GPTQ, vision) pin every file this way, the weights as well as the tokenizer and config.

The package ships the pointer as ordinary content, and the weights aren't in the package. They're
downloaded on first use, or ahead of time with `fetch`, into a cache keyed by content and shared by
all environments, then hardlinked into the environment. Uninstalling removes the pointer, and the
automatic GC removes cached files that no environment uses anymore.

### Version 2 contract

The core and the plugin only accept `schema_version: 2`. They require `model_id`, `format`, `quant`,
`engine`, `task`, `license`, `source_revision`, `weights_subpath`, and `files`. Unknown keys are kept,
so compatible metadata can be added without changing the schema. `model_id` must be a single safe
path component. The id `engines`, in any capitalization, is reserved for the engine descriptor
directory, so pointer discovery and orphan cleanup never treat that directory as a model, even on
filesystems that ignore case.

For remotely fetched files, `source_revision` is an immutable 40-character commit, `source_url` is
HTTPS, `size_bytes` is a positive integer, and `filename` is one relative path component. Every file
requires a lowercase SHA-256 digest.

Optional fields add engine and provenance metadata without changing materialization:

- `layout` maps a declared `filename` to a relative POSIX subpath of one or two components
  (`{"config.json": "encoder/config.json"}`). Weights are still materialized in one flat directory.
  An adapter whose engine loads a nested tree builds that tree from the map (see the decision task
  below).
  `conda-model-core` validates every value with the same path-component rules as `filename`, and refuses two
  files on one path or a file path reused as a directory.
- `interface` names the request and response format a model's `serve` uses, for example
  `"systemone/v1"`. It's for information only and doesn't select a serve entry.
- `engine_args` is the single source of model-specific launch flags for descriptor-driven
  `serve` and llama.cpp's temporary decision server. It is an array of literal, non-empty argv
  strings with no NUL bytes, placeholder expansion, environment expansion, or shell interpretation.
  It rejects the listed binding, authentication, TLS, and model-selection flags: `--host`, `--port`,
  `--api-key`, `--api-key-file`, `--ssl-key-file`, `--ssl-cert-file`, `-m`, and `--model`, including
  their `--flag=value` forms. That generic list is not exhaustive for every engine. The llama-server
  decision path additionally validates its own option vocabulary and aliases before launch.
- `source_purl` is optional provenance. It doesn't replace the URLs, revision, sizes, and hashes
  that authorize fetching. It must start with `pkg:`. For
  `pkg:huggingface/...@<rev>`, `<rev>` must equal `source_revision`. Existing pointers need not add
  it.

A single-file model sets `weights_subpath` to its declared filename. Multi-file directory models and
solve-only pointers use an empty value. Solve-only pointers also use `files: []`. Readers reject an
unsupported schema or invalid path before starting network activity or writing model data.

Changing the meaning of an existing field requires a new schema version. Package generation must use
the `conda-model-core` validator, and readers must support a new version before packages begin emitting it.
This validator is the first supported definition of version 2. Packages built by hand before it
existed were never a published format and must be rebuilt against it. The
[pointer JSON Schema](https://github.com/modelconda/conda-model-core/blob/main/schemas/conda-model.v2.schema.json)
is the machine-readable definition. Checks that span several fields or touch the filesystem stay in
the `conda-model-core` validator.

### Engine descriptor contract

Every engine package installs one schema-v1 descriptor, including an engine with no server:

```text
<prefix>/share/conda-model/engines/<engine>/conda-model-engine.json
```

The descriptor names its `engine` and wrapped `runtime`, and maps exact pointer `task` values to
`serve` entries. An entry declares a binary, an argument template, a protocol, an endpoint, optional
authentication, and whether user extra arguments are accepted. Templates support only `${PYTHON}`,
`${PREFIX}`, `${WEIGHTS}`, `${HOST}`, and `${PORT}`. Binaries resolve inside the target prefix, never
through the ambient `PATH`. On Windows, `.bat` and `.cmd` wrappers are refused even when explicitly
named, because the operating system can launch them through a shell. Install a native executable
instead. A native executable elsewhere in the prefix is preferred over a batch wrapper.

The proposed portable contract covers `schema_version`, `engine`, `runtime`, and `serve`. Conda-model
also recognizes these optional top-level extensions:

- `module` names a dotted Python adapter module. It is required when a `run` entry uses `python`.
- `run` maps a task to an execution mode for `run` or `decide`, and `chat` maps a task to a chat mode.
  The installed `conda-model-core` defines which tasks and modes are allowed. `python` runs an
  adapter. The other modes are handlers built into `conda-model-core`, and can't run arbitrary
  commands.

For a Python run mode, `conda-model-core` runs the named module with the target prefix's Python in
isolated mode, with a verb and arguments that depend on the task. A new engine can implement the
supported tasks with an adapter, without a dispatch table keyed by engine name. Adding a native mode
needs a change to the core and to the descriptor format. The current native modes stay built in
until a separate decision about where that code belongs.

An empty `"serve": {}` means a known engine without a serve path, which is different from a missing
descriptor. A missing, unreadable, or invalid descriptor is an engine installation error that tells
the user to reinstall the engine. There's no hardcoded fallback for serving. Conda-model requires `run.decision` to be `python` or
`systemone-server` before serving a decision task. For `python`, the decision serve entry must use
`${PYTHON}` and begin its arguments with `-I`, `-m`, the declared `module`, `serve`, `${PREFIX}`,
`${WEIGHTS}`. The `systemone-server` entry must use `llama-server` with `-m`, `${WEIGHTS}` first.
`conda-model-core` also checks that the weights are GGUF and validates the pointer's arguments, and
rejects any other model selection. Both commands must include `--host`, `${HOST}` and `--port`,
`${PORT}` exactly once. Missing decision run metadata fails with an instruction to upgrade the
engine, and an incompatible serve command fails with an instruction to reinstall or upgrade. These
checks are conda-model's own behavior. The proposed portable format only covers serving and doesn't
require them.

For a selected entry, launch order is:

```text
resolved binary → descriptor argv template → authentication → pointer engine_args → user flags
```

An authentication flag and key occupy the authentication position in argv. Environment-based
authentication instead sets the named variable in the child environment. If the entry has no `auth`
and the caller asks for `--api-key`, `conda-model-core` refuses instead of starting a server without
authentication. When `extra_args` is false, user flags are ignored with a warning. Each build's
descriptor is byte-identical on every platform. `llamacpp-engine`'s forge build leaves out the
decision capability because its pinned runtime doesn't support it, and every other engine uses the
same descriptor in both ecosystems. Platform differences come from the placeholders and from looking
up executables inside the prefix.

The [engine descriptor JSON Schema](https://github.com/modelconda/conda-model-core/blob/main/schemas/conda-model-engine.v1.schema.json)
is the machine-readable definition. It validates the conda-model extensions as well as the proposed
portable fields. The safety checks for serving that span several fields stay in
`conda-model-core`. The draft engine descriptor CEP specifies the portable behavior, and the draft
pointer CEP defines `engine_args` and `source_purl`.

#### Core and engine version skew

The conda plugin uses the `conda-model-core` in the environment where conda runs, while the
descriptor, engine, and adapter are in the target prefix. `cm` uses its own installed copy. The table describes the
checked-in engines, not arbitrary future engines. "Old" means the unreleased core from before
descriptor-driven dispatch: its v1 validator ignores `run`, `chat`, and `module`, and its run/chat
dispatch is keyed by engine name. "New" means the descriptor-driven core and descriptors with these
extensions. Tests exercise both frontends of the new core with old and new descriptors, stubbing
inference. The old-core column is no longer tested, and a skew test against the first public
release will replace it.

| Task and verb | New core + old descriptor | New core + new descriptor | Old core + either descriptor |
|---|---|---|---|
| Text generation `run` | Upgrade engine: run metadata absent | Declared mode runs | Known engine's hardcoded handler runs |
| Text generation `chat` | Upgrade engine: metadata absent | Declared REPL runs, otherwise no REPL | Known llama.cpp/MLX REPL, otherwise no REPL |
| Text generation `serve` | Existing serve entry works | Existing serve entry works | Existing serve entry works |
| Decision `run` / `decide` | Upgrade engine: run metadata absent | Declared mode runs when supported, forge llama.cpp has no decision path | Known engine's hardcoded handler runs |
| Decision `serve` | Upgrade engine: safety metadata absent | Declared path runs with its safety checks, forge llama.cpp has no decision path | Descriptor serve path runs, only the named llama.cpp engine gets the old GGUF guard |
| Speech, vision, image `run` | Upgrade engine: run metadata absent | Declared mode runs, `cm` directs speech/vision to the plugin | Known engine's hardcoded handler runs, same `cm` limitation |
| Speech, vision, image `chat` / `serve` | No chat or serve path | No chat or serve path | No chat or serve path |
| Embedding / ONNX `run` | Upgrade engine: metadata absent | No declared run path | Solve-only, no handler |
| Embedding / ONNX `chat` / `serve` | No chat or serve path, or upgrade when text chat metadata is absent | No chat or serve path | No chat or serve path |

A missing `run` extension is ambiguous even for a solve-only engine, so the new core asks for an
upgrade instead of assuming there's no handler. The current ONNX descriptor uses an empty `run` map
to declare that it has no run path. For text chat, a descriptor with neither `run` nor `chat` also
gets an upgrade instruction, while a `run` map without a chat entry means there's no REPL. Serving
anything other than a decision model needs no extension metadata. The compatibility checks for
serving a decision model run when the serve capability is resolved, before any weights are fetched
or anything is launched, and an incompatible entry is an error, never an advertised capability.

The old validator accepts the new fields but ignores what they mean. Old clients can therefore use
hardcoded handlers instead of the modes a newer descriptor declares, without telling the user, and
they don't enforce the new decision serve checks. Their behavior isn't a safety guarantee for new or
renamed engines.

In particular, an old host core can attempt decision `run` on the forge llama.cpp engine even
though its descriptor omits that capability. The solver does not catch that gap, so manually
installing a main-only decision pointer beside the forge engine remains unsupported. Upgrade the
core and plugin in conda's environment together with the target engine before relying on those
checks. When the new core rejects an unknown mode or schema version, it suggests reinstalling and
upgrading `conda-model-core` in the environment the command runs from. An older core may instead
ignore a field it doesn't know, so a new capability that has to be enforced needs explicit
coordination between versions. These results alone do not justify widening the `conda-model-core`
pins or deciding a descriptor version bump.

Descriptor v1 remains provisional for the portable serve contract. Revisit a versioned capability or
compatibility path if third-party clients must serve decisions from older descriptors.

### Materialization and failures

Explicit `fetch`, `run`, `chat`, `serve`, and `decide` operations are strict. They succeed only after every
declared file exists as a regular file and matches its declared size and SHA-256 digest. Existing
environment files and shared cache entries are checked before use. A failed download, integrity
check, or filesystem operation prints one diagnostic to stderr and exits with status 1. Invocation
errors exit with status 2. After the weights are in place, the engine's exit code is passed through.

Installing a model package installs its pointer but not its weights. They're downloaded on the first
`run`, `chat`, `serve`, or `decide`, or by an explicit `fetch`. The conda plugin fetches them during
installation only when `CONDA_MODEL_PREFETCH` is exactly `"1"`. conda's offline mode skips this
prefetch. It's a best-effort speedup, so a failure never aborts the installation, and the next
`fetch` or run tries again and reports the failure.

Without prefetch, an online install that isn't quiet may print a notice for models whose weights
haven't been downloaded yet. The notice checks only file type and size, without hashing cached
files, and the weights are still verified before use. The draft CEP on client behavior for weights
specifies lazy installation, opt-in prefetch, verification, cache ownership, and cleanup.

Downloads use unique staging files and are published atomically. Concurrent downloads of the same
digest converge on one verified cache entry. Completed files from a partial multi-file download stay
in place for the next retry, but the model is never launched until every file verifies. A small
per-file ownership receipt lets cleanup recognize materialized copies when the cache is on another
filesystem and hardlinking isn't possible. Installed package records take precedence over those
receipts and over cache hardlinks: cleanup keeps any path tracked in `conda-meta` and discards stale
receipts. If package ownership metadata cannot be read safely, environment cleanup retains the
file instead of guessing.

Cache cleanup removes only unreferenced digest-named files from a cache carrying the conda-model
ownership marker. An unmarked nonempty cache override is not adopted or cleaned. `conda model list`
and `info` avoid hashing multi-gigabyte files. Their `present` status means every declared file is a
regular file of the expected size. `fetch` always checks the full digest, and the commands that launch
a model check it unless a verification stamp shows the file hasn't changed (see below). An explicit
`CONDA_MODEL_CACHE` may be shared by unrelated roots, so automatic cleanup never deletes its cache
blobs. The user who configured that location manages its retention.

### Verification stamps

Hashing every file on every launch costs seconds for a 2 GB model and minutes for a 140 GB one. So
after a file verifies in full, `conda-model-core` records a stamp at
`<cache>/verified/<sha256>-<st_dev>-<st_ino>.json` holding the file's size, `mtime_ns`, and
`ctime_ns`. A later `run`, `chat`, or `serve` (and `python -m conda_model_core.ensure`) skips the
hash when the file is the same inode with the same size and times. The stamp is keyed on the inode,
so a hardlink in an environment shares its cache file's stamp, and a copied file gets its own. Publishing a
fetched file records its stamp, so the first run after a download does not hash it again. The file
is stamped only after the atomic rename, because the rename itself moves ctime.

This is safe because on POSIX a user can't set ctime. Any write, truncate, `chmod`, `utime`, link,
unlink, or rename changes it, so the content can't change without invalidating the stamp.
Hardlinking a cached file into a new environment therefore costs one extra hash. The stamps live in
the same user-writable cache as the files, so they don't add anything to trust: anyone who could
forge a stamp could just as well replace the file. A stamp cannot catch silent media corruption that leaves the inode untouched.
`fetch` (`conda model fetch`, `cm fetch`) ignores stamps and re-hashes every file, which makes it the
explicit re-verify verb for CI. A corrupt or unreadable stamp counts as absent. A stamp that cannot
be written (for example, a read-only cache) only means the next launch hashes again. Windows always
hashes in full, because `st_ctime` is creation time there and mtime can be set by users. Cache
cleanup removes the stamps of blobs it has reclaimed.

### Derived layer shards (AirLLM)

Before its first run, AirLLM splits the checkpoint into one file per layer. The split is written to
`<cache>/derived/airllm/<key>/`, never into the environment's verified weights directory. `key`
digests the AirLLM version, the shard format, and every declared file's name and SHA-256, so
environments with identical weights share one split. The split runs once under an exclusive lock
and is marked `.complete` only after AirLLM's load returns cleanly. A partial split is discarded and
redone. Before splitting, it requires free space of 1.1 × the declared weight bytes and otherwise
fails with a disk-space diagnostic.

The split is produced inside the environment by the `conda-model-airllm` adapter (which
`airllm-engine` depends on). After reading the installed pointer, `conda-model-core` invokes the adapter
with the target environment's Python as `python -I -m conda_model_airllm`. One adapter process takes
the lock, ensures the environment's reference token, and, when the split is missing, constructs the
model (AirLLM splits, then loads) before writing `.complete`. It releases the lock before generating,
which is safe because the environment's token keeps the split from being collected. The on-disk
contract (`.lock`, `.ref`, `.retain`, `.complete`, the
`.airllm-ref-<key>` token) and its cleanup stay in `conda-model-core`, because `conda remove` runs cleanup
from `base`, where the adapter is never installed.

Refcounting follows the weights rule. `<derived>/.ref` is hardlinked into each environment's model
directory, so its link count is the number of environments using the split. Environment cleanup
reaps a token once its pointer is gone, and cache cleanup deletes a derived directory whose `.ref`
has no other links. When the cache is on another filesystem the hardlink is impossible: the split
is kept, marked `.retain`, never collected automatically, and one notice is printed.

## 3. The run verb

conda-model doesn't implement inference itself. The engine's own binary (`llama-run`, `mlx_lm`,
`whisper.cpp`, …) generates the output. Those binaries expect a path to the weights, while users
know the model by name, and `conda model run` connects the two:

1. read the `conda-model.json` pointer for the named model,
2. make sure the weights are present (lazy fetch if not),
3. load the pointer's `engine` descriptor and select the task's run mode,
4. hand off to a built-in handler or the declared Python adapter with the resolved path.

It loads in `base`, so it needs no `conda activate`. The verbs:

| verb    | does                                                        |
|---------|-------------------------------------------------------------|
| `run`   | one-shot inference                                          |
| `decide`| one decision: a state plus typed questions (decision models)|
| `chat`  | interactive REPL (text-generation engines)                  |
| `serve` | foreground HTTP endpoint: OpenAI-compatible for text-gen, `/v1/systemone` for decision |
| `list`  | installed model names, `--json` prints the local inventory  |
| `info`  | pretty-print the pointer                                    |
| `fetch` | prefetch + verify weights now (all installed, or named)     |
| `search`| discover installable models in the configured channels     |

See the [installed-model inventory reference](reference/commands.md#installed-model-inventory) for
`cm list [--json]`, `conda model list --json`, and the version-1 JSON fields.

`serve` uses the protocol of the engine's own server: the OpenAI-compatible API for text generation,
and `/v1/systemone` for decision models. The supported speech, vision, and text-to-image tasks run
through `run`, and `serve` reports that they have no serve path.

These task, engine, and command combinations are supported:

| task                   | engine                  | `run` | `chat` | `serve` |
|------------------------|-------------------------|-------|--------|---------|
| text-generation        | `llamacpp-engine`       | yes   | yes    | yes     |
| text-generation        | `mlx-engine`            | yes   | yes    | yes     |
| text-generation        | `vllm-engine`           | yes   | no     | yes     |
| text-generation        | `airllm-engine`         | yes   | no     | no      |
| decision               | `llamacpp-engine`       | yes¹  | no     | yes     |
| speech-to-text         | `whispercpp-engine`     | yes   | no     | no      |
| image-text-to-text     | `llamacpp-engine`       | yes   | no     | no      |
| text-to-image          | `diffusers-engine`      | yes²  | no     | no      |
| embedding              | `llamacpp-engine`       | no    | no     | no      |
| text-generation        | `onnx-engine`           | no    | no     | no      |

¹ `run` on a decision model takes the same arguments as `decide`.
² `run` writes one PNG (`-o out.png`, default `./<model>-<UTC time>-<seed>.png`) and prints its
path. `-- --seed N --steps N --width W --height H --guidance G` override the pointer's
`generation` defaults.

Embedding and ONNX packages can be installed but not run yet. A task and engine pair that isn't
listed is refused before any weights are fetched, and no other engine is picked instead.

`doc-summarizer` reads the same pointer and calls the llama.cpp dispatcher in `conda-model-core` on
stock conda, without the plugin. The run verb makes running a model by name convenient, but nothing
else depends on it.

### The decision task

A decision model reads a *state* (text, or a JSON object/array) and answers typed questions in one
forward pass: `choice` (which option), `score` (where on ordered levels), and `noul` (is this
statement true). Every answer is a calibrated probability distribution, and no text is generated.

```console
$ conda model decide laya-en-421m "Customer: I was charged twice and nobody answers the phone." \
    --choice department=billing,technical,shipping --noul "refund=The customer wants a refund."
✓ laya-en-421m  2 questions answered in 1s
QUESTION    ANSWER   CONFIDENCE  PROBABILITIES
department  billing  0.97        billing=0.98 shipping=0.01 technical=0.00
refund      true     0.62        true=0.81 false=0.19
```

The state may also be `@file` or `-` (stdin). `--score ID=low,mid,high` asks for a level,
`--ask ID="…"` sets a question's instructions (default: its ID), `--questions FILE` supplies a full
systemone `questions` object, and `--json` prints the raw response. `cm decide` takes the same
arguments.

The request and response format lives in `conda-model-core`, and the engine code stays out of it:

1. `conda_model_core.decision` builds and validates the request (per type: 1–255 choice options,
   at least two score levels, optional `true`/`false` noul criteria) and checks it against the
   engine's limits (`decision.limits_for`: llama.cpp takes at most 10 score levels) before the
   weights are fetched, so a typo doesn't cost a download.
2. The engine answers (below).
3. `conda-model-core` checks that every question is answered with its type's fields, then prints the
   table (or the JSON) on stdout, after a `✓ <model>  N questions answered in Xs` line on stderr.

Failures use typed errors, which `cm` and `conda model` print with
the same exit codes: `DecisionRequestError` (exit 2), and `DecisionEngineError` or
`DecisionResponseError` (exit 1).

#### On llama.cpp: a temporary `llama-server`

llama.cpp has no one-shot decision CLI. Its `llama-server` (`pkgs/main` 0.6.0, conda-forge 13209, and later) answers the
`POST /v1/systemone` contract itself, so `dispatch._run_llamacpp_decision` (with
`conda_model_core/llama_server.py`) runs one for the length of a single decision:

1. Before `serve` starts llama-server, and before `decide` starts its temporary server, a guard reads
   the GGUF header and cross-checks the pointer. A file without `<arch>.decision.type` is not a
   decision model and is refused. The pointer's `engine_args` must contain `--ctx-size N`, where N is
   no greater than the header context. For the `laya` and `clef` types, `--batch-size` and `--ubatch-size` must also
   equal N so the whole prompt fits in one micro-batch. Decoder types such as Kev and lev don't
   require those flags. The guard treats their short and underscore aliases as the same options and
   rejects duplicates. Pointer arguments may only use a small set of validated llama-server options.
   The decision descriptor may also set validated execution options, but no model, context, or batch
   options, and its authentication, if any, must use `--api-key`. Unknown options are refused.
   Arguments after `--` are the user's own overrides, and the guard doesn't check them. A violation raises
   a typed error naming the pointer.
2. It starts `llama-server -m <gguf> --host 127.0.0.1 --port <free port>` plus the pointer's
   `engine_args` and any native flags after `--`, with the server's log in a temp file, and polls
   `/health`. The pointer alone decides the launch arguments. The header is only checked for
   correctness and used by the
   [authoring helper](https://modelconda.github.io/recipes/package-authoring/#author-a-model-pointer),
   and launch arguments are never derived from it. Meanwhile `conda-model-core` draws a status line,
   on a terminal only, and `--verbose` shows the server's own log instead.
3. It POSTs the request in the shape llama-server requires (`decision.systemone_body`): list-shaped
   `choice` criteria become an object, and `noul` criteria keys are lowercased. Validation has
   already refused, for every engine, `noul` keys that differ only in case (`true` and `TRUE`), so
   lowercasing never drops a description. It keeps the original request to validate the answer.
   Both requests bypass any `HTTP_PROXY`/`HTTPS_PROXY`, since the server is always on loopback.
4. It always stops the server, including on errors and Ctrl-C. A 400 becomes a request error with
   the server's message. A 501, a failed start, or a crash becomes an engine error that quotes the
   end of the server's log.

`conda model serve` on a GGUF decision model runs the same `llama-server` with the same pointer
`engine_args` in the foreground, so `/v1/systemone` (and `/health`) are llama.cpp's own,
and clients send llama-server's request shape. It accepts less than the retired Laya app did: `choice`
criteria must be an object, `noul` criteria keys must be exactly `"true"`/`"false"`, a `score`
question takes 2–10 levels, and there is no `/v1/systemone/batch`, `option_order` or `labels`.
llama-server answers a `noul` question with its probability only, and the table shows `|2p - 1|` as
its confidence.

## Where the code lives, and the plugin/core split

The dispatch logic lives in [`conda-model-core`](https://github.com/modelconda/conda-model-core),
which doesn't depend on conda, so conda and pixi always run the same code:

- `dispatch.py`: the hand-off for `run`, `chat`, and `decide` to a built-in handler or a Python
  adapter, chosen by the descriptor, and `serve` driven by the descriptor.
- `engine_descriptor.py`: validates and securely loads schema-v1 descriptors, and selects the task.
- `decision.py`: the decision request and response format and its shared CLI arguments.
- `llama_server.py`: the GGUF decision header guard and the temporary `llama-server` that `decide`
  uses on llama.cpp.
- `ensure.py`: lazy weight materialization that checks for existing files first and can run
  repeatedly.
- `inventory.py`: the versioned local model inventory, including serve metadata from the descriptor
  and GPU memory floors from the installed packages.
- `fetch.py`: streaming download, SHA-256 verification, and atomic move.
- `paths.py`: resolves the shared cache and the weight paths in each environment, and names the
  files in a derived layer-shard directory, which the AirLLM adapter also uses.
- `exceptions.py`: the public errors for pointers, materialization, disk space, descriptors, and
  decisions.
- `gc.py`: cache cleanup that checks ownership, including derived layer shards.
- `cli.py` and `bin/cm`: the `cm` command, which works without conda and without activating the
  environment.

Adapters and applications depend on `conda-model-core >=0.2,<0.3` and import these names, which stay
stable within the 0.2 series: `ensure.load_pointer`, `ensure.validate_layout`, `ensure_weights`, the
classes in `exceptions`, `progress.StatusLine` and `fmt_elapsed`, `dispatch.verbose_enabled`,
`dispatch.MSG_PREFIX_ENV` and `dispatch._run_llamacpp`, `decision.validate_request`, the AirLLM
layer-shard names in `paths`, and the `cli` entry point. Everything else may change in a patch
release. A documented API will replace this list.

The AirLLM adapter, [`conda-model-airllm`](https://github.com/modelconda/conda-model-airllm), is a
separate package that only AirLLM environments install. Its `layer_shards.py` produces the derived
split, and `driver.py` loads the model and generates with AirLLM. `conda-model-core` reads the
installed pointer and runs the adapter with the target Python as `python -I -m conda_model_airllm`.
The diffusers adapter, [`conda-model-diffusers`](https://github.com/modelconda/conda-model-diffusers),
has the same shape for a standard engine. `layout.py` builds the pipeline tree and refuses any
`model_index.json` component that isn't a diffusers or transformers class, `generation.py` validates
the request against the pointer's `generation` defaults, and `driver.py` loads the stock pipeline
fully offline and writes the PNG. `conda-model-core` runs it as `python -I -m conda_model_diffusers`.
Neither adapter has a public command of its own.

The plugin (`src/conda_model/`) supports conda 25.5 or newer and Python 3.11 or newer. Its entry
point only imports conda-model code inside the hook functions and actions. Each hook takes its
public types from `conda.plugins.types` and imports only the code it needs:

- `conda_virtual_packages` → `CondaVirtualPackage` → reports `__gpu_mem` (`gpu_mem.py`).
- `conda_post_solves` → `CondaPostSolve` → refuses builds that need too much GPU memory
  (`vram_gate.py`).
- `conda_subcommands` → `CondaSubcommand` → the `conda model` command (`subcommand.py`).
- `conda_pre_transaction_actions` → `CondaPreTransactionAction` → notices about weights that
  haven't been downloaded, and a best-effort prefetch only with `CONDA_MODEL_PREFETCH=1`, skipped
  offline (`prefetch.py`).
- `conda_post_commands` → `CondaPostCommand` → automatic cache GC (`gc.py`).

`__gpu_mem` comes from NVML on NVIDIA systems and from Metal on Apple Silicon. If neither reports a
value, the virtual package is absent and the compatibility check lets the install go ahead. When it is
present, conda-libmamba-solver 26.7 and newer enforce model constraints natively. Solver releases
before 26.7 and the classic solver use the post-solve compatibility check. Every linked model is
checked against its new floor, including same-name updates.

Dispatch always uses the `engine` named in the pointer and never picks another one. `run`, `chat`,
and `decide` select a supported mode for the task from the descriptor. `serve` needs an entry that
matches the pointer's task exactly and, for decision models, the extra safety metadata described
above.

Every engine package depends on `conda-model-core`, so the dispatch code is always installed,
whether or not the plugin is. That's why the same packages also run
[under pixi without the plugin](pixi.md).
