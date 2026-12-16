# How it works

For the connected visual overview, start with
[architecture](explanation/architecture.md). This page is the implementation
reference for [the model tutorial](tutorials/first-model.md) and
[the application tutorial](tutorials/first-application.md).

An inference stack combines system libraries, a Python (or native)
engine, and model weights. conda-model puts all three in one solver graph so `conda install`
resolves the whole thing. Declared engine and platform requirements reject
incompatible combinations. Capacity checks require the plugin to report VRAM.

There are three moving parts: the **packages** the solver reasons over, the **pointer file** each
model install leaves on disk, and the **run verb** that turns a model name into a running process.

## 1. The packages, and the matching

Everything is an ordinary conda package. The solve has no `conda model` logic. It uses the stock
libmamba solver reading normal metadata.

- **Model packages** (`qwen2.5-0.5b`, `qwen2.5-7b`, …) are bare-named; the weight `format`/`quant`
  are build-string variants (`{format}_{quant}_{hash}_{build_number}`) selected by MatchSpec. They carry
  a small pointer file (see below) and `depends` edges to a compatible engine, without weights.
- **Engine packages** (`llamacpp-engine`, `vllm-engine`, `mlx-engine`, `airllm-engine`,
  `whispercpp-engine`, `onnx-engine`, `diffusers-engine`, and the interim `laya-engine`) depend on
  the real runtime (`llama.cpp`, `vllm`, `airllm`, `diffusers`, `laya`, …)
  and declare their hardware needs.
- **Tool packages** (`doc-summarizer`) list a model in their own `run` dependencies.

Two kinds of constraint make the match trustworthy:

**Format → engine.** Each model build depends on an engine that can load its format. GGUF
builds require `llamacpp-engine`, GPTQ builds require `vllm-engine`, MLX builds require
`mlx-engine`, unquantized `safetensors` builds require `airllm-engine`, `diffusers` pipelines
require `diffusers-engine`, and `laya` decision checkpoints require `laya-engine`. These dependencies do
not exclude an unrelated model using another engine.

Different-format models can share an environment when their runtime dependencies are compatible.
The optional `model-format` package enforces one format across the environment when explicitly
installed or required by an application. `conda model install --format` and `--engine` also install
that mutex. A direct build selection such as `qwen2.5-7b[build=gptq_*]` selects that model's
representation without adding the mutex.

The pointer's `task` selects the operation after installation. GGUF text and vision models
use llama.cpp, while the Whisper `ggml` model uses whisper.cpp. On the main channel, whisper.cpp
1.9.5 build 0 links the same shared `libllama` as llama.cpp 0.6.0, so Whisper and llama.cpp models
can share an environment. A Whisper-only solve selects the newer build 1, which links `libllama`
0.9.0; when a llama.cpp model is in the same solve, the solver selects build 0 instead.
conda-forge's whisper.cpp (1.9.3) still vendors ggml and
constrains llama.cpp away, so on the forge channel those engines require separate environments,
even without the format mutex.

**Hardware → virtual packages (`__cuda`, `__gpu_mem`).** conda already introspects hardware as
virtual packages. A CUDA-only engine depends on `__cuda`, so on a box without an NVIDIA GPU it's
refused before install. Native conda has no *memory* virtual package, so the plugin adds one:
`__gpu_mem` reports addressable VRAM (NVML on NVIDIA, Metal's `recommendedMaxWorkingSetSize` on Apple
Silicon) as a solvable fact.

`__gpu_mem` is a coarse floor rather than a fit model. Real headroom depends on quant,
context length, and KV-cache size, none of which a single `>=N` captures. It reliably catches the
gross mismatch ("40 GB-class stack on an 8 GB card") when capacity is reported
and the check completes successfully. It is not a right-sizing tool. An absent
report or an internal compatibility-check failure does not block installation. The
{download}`draft __gpu_mem CEP <../spec/ceps/cep-XXXX-gpu-mem-virtual-package.md>` defines the portable
virtual-package semantics.

For AirLLM builds, `__gpu_mem` means something different: a **per-layer** floor. AirLLM streams
one decoder layer at a time from disk, so `llama-3.3-70b[build=safetensors_*]` declares
`__gpu_mem >=4` while its GGUF build declares `>=48`. On a 4 GB GPU the GGUF build is refused and
the safetensors build installs. The real limits then move off the solver: free disk space (the
checkpoint plus a same-sized layer split), host RAM, and disk bandwidth. Per-token time is roughly
model bytes ÷ disk bandwidth, which is why AirLLM is `run`-only. Its output is condensed to one
stderr status line, drawn by the `conda-model-airllm` adapter before it imports torch, so the
multi-second import is visible (`⠸ tinyllama-1.1b  token 8  ▰▰▰▰▰▰▱▱▱▱  layer 14/22 · 2.2 s/tok · 15s`), plus a `✓`
summary; `--verbose` or `CONDA_MODEL_VERBOSE=1` shows AirLLM's raw per-token progress instead.

### You pick the engine; the solver only refuses

Letting conda auto-select an engine per host (laptop → llama.cpp, GPU box → vLLM) was built and then
**removed**. llama.cpp also runs on GPUs, so on capable hardware *both* builds are satisfiable and the
solver's tiebreak is arbitrary. It could silently override a deliberately chosen engine.

Format/engine is **chosen explicitly by the user** through a build-string variant selected by MatchSpec
(`[build=gguf_*]` → llama.cpp, `[build=gptq_*]` → vLLM, `[build=mlx_*]` → MLX,
`[build=safetensors_*]` → AirLLM, `[build=onnx_*]` → ONNX). Build numbers prefer `gguf_q4km_*` on
every subdir; MLX, GPTQ, and safetensors are explicit-only. The
pinned llama.cpp 0.6.0 is included in `current_repodata.json`. Hardware virtual
packages do exactly one job:
**refuse** a pick the machine cannot run. They never *choose*. You get the requested engine or a clear
refusal, without a silent substitution.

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

Two pointer properties make "same lockfile → same weights" hold:

- **`source_revision` is an immutable commit**, never a mutable branch. The default tag can advance
  upstream without changing what this package fetches.
- **Every file carries a `source_sha256`.** The fetch streams the bytes, hashes them, and discards
  the download on any mismatch. Nothing unverified is linked into the env. Multi-file models
  (MLX, GPTQ, vision) pin *every* file this way, weights and tokenizer/config alike.

The package ships the pointer as ordinary content. The weights are **not** in the package. They
materialize lazily on first use (or eagerly with `fetch`), stream into a content-addressed cache
shared across environments, and hardlink into the env. Uninstall removes the pointer; the automatic
GC reclaims cache blobs no environment references anymore.

### Version 2 contract

Core and plugin readers accept `schema_version: 2` only. They require `model_id`, `format`,
`quant`, `engine`, `task`, `license`, `source_revision`, `weights_subpath`, and `files`. Unknown keys
are retained so compatible metadata can be added without changing the schema. `model_id` must be one
safe path component. The id `engines` and every case variant are reserved for the engine-descriptor
subtree, so pointer discovery and orphan cleanup never treat that subtree as a model, including on
case-insensitive filesystems.

For remotely fetched files, `source_revision` is an immutable 40-character commit, `source_url` is
HTTPS, `size_bytes` is a positive integer, and `filename` is one relative path component. Every file
requires a lowercase SHA-256 digest.

Optional fields add engine and provenance metadata without changing materialization:

- **`layout`** maps a declared `filename` to a relative POSIX subpath of one or two components
  (`{"config.json": "encoder/config.json"}`). Weights are still materialized flat; an adapter whose
  engine loads a nested tree builds that tree from the map (see the decision task below).
  `conda-model-core` validates every value with the same path-component rules as `filename`, and refuses two
  files on one path or a file path reused as a directory.
- **`interface`** names the request/response contract a model's `serve` speaks, e.g.
  `"systemone/v1"`. It is informational and does not select a serve entry.
- **`engine_args`** is the single source of model-specific launch flags for descriptor-driven
  `serve` and llama.cpp's temporary decision server. It is an array of literal, non-empty argv
  strings with no NUL bytes, placeholder expansion, environment expansion, or shell interpretation.
  It rejects the listed binding, authentication, TLS, and model-selection flags: `--host`, `--port`,
  `--api-key`, `--api-key-file`, `--ssl-key-file`, `--ssl-cert-file`, `-m`, and `--model`, including
  their `--flag=value` forms. That generic list is not exhaustive for every engine. The llama-server
  decision path additionally validates its own option vocabulary and aliases before launch.
- **`source_purl`** is optional provenance, not a replacement for the URLs, revision, sizes, and
  hashes that authorize fetching. It must start with `pkg:`. For
  `pkg:huggingface/...@<rev>`, `<rev>` must equal `source_revision`. Existing pointers need not add
  it.

A single-file model sets `weights_subpath` to its declared filename. Multi-file directory models and
solve-only pointers use an empty value. Solve-only pointers also use `files: []`. Readers reject an
unsupported schema or invalid path before starting network activity or writing model data.

Changing the meaning of an existing field requires a new schema version. Package generation must use
the `conda-model-core` validator, and readers must support a new version before packages begin emitting it.
This validator is the first supported definition of version 2. Earlier hand-built PoC artifacts were
never a published contract and must be rebuilt against it. The canonical machine-readable contract
is the repo-root [pointer JSON Schema](../schemas/conda-model.v2.schema.json), with cross-field and
filesystem checks retained in the `conda-model-core` validator.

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
instead; a native candidate elsewhere in the prefix is preferred over a batch wrapper.

The proposed portable contract covers `schema_version`, `engine`, `runtime`, and `serve`. Conda-model
also recognizes these optional top-level extensions:

- `module` names a dotted Python adapter module. It is required when a `run` entry uses `python`.
- `run` maps a task to an execution mode for `run` or `decide`; `chat` maps a task to a chat mode.
  Supported tasks and modes are constrained by the vocabulary of the installed `conda-model-core`. `python` is the
  adapter extension path; the other modes are handlers built into `conda-model-core`, not arbitrary commands.

For a Python run mode, `conda-model-core` invokes the named module with the target prefix's Python in
isolated mode; its verb and arguments depend on the task. New engines can implement supported tasks
with adapters without adding an engine-name dispatch table. Adding a native mode instead requires a
core and descriptor-vocabulary change. The current native modes remain built-in pending a separate
boundary decision.

An empty `"serve": {}` means "known engine, no serve path", not a missing descriptor. A missing,
unreadable, or invalid descriptor is an engine installation error that advises reinstalling the
engine; there is no hardcoded serve fallback. Conda-model requires `run.decision` to be `python` or
`systemone-server` before serving a decision task. For `python`, the decision serve entry must use
`${PYTHON}` and begin its arguments with `-I`, `-m`, the declared `module`, `serve`, `${PREFIX}`,
`${WEIGHTS}`. The `systemone-server` entry must use `llama-server` with `-m`, `${WEIGHTS}` first;
`conda-model-core` also runs the GGUF and pointer-argument guard and rejects another model selection. Both
commands must include `--host`, `${HOST}` and `--port`, `${PORT}` exactly once. Missing decision run
metadata fails with an instruction to upgrade the engine; an incompatible serve command fails with a
reinstall or upgrade instruction. These checks are conda-model behavior, not requirements of the
proposed serve-only portable contract.

For a selected entry, launch order is:

```text
resolved binary → descriptor argv template → authentication → pointer engine_args → user flags
```

An authentication flag and key occupy the authentication position in argv. Environment-based
authentication instead sets the named variable in the child environment. If the entry has no `auth`
and the caller requests `--api-key`, `conda-model-core` refuses rather than starting an unauthenticated
server. When `extra_args` is false, user flags are warned about and ignored. Descriptor content is
byte-identical across subdirs for each build. `llamacpp-engine`'s forge build omits the decision
capability because its pinned runtime lacks it; all other engines use the same descriptor across
ecosystems. Platform differences come from placeholders and prefix-local executable lookup.

The canonical machine-readable contract is the repo-root
[engine descriptor JSON Schema](../schemas/conda-model-engine.v1.schema.json). It validates the
conda-model extensions as well as the proposed portable fields; cross-field serve safety checks remain
in `conda-model-core`. The
{download}`draft engine-descriptor CEP <../spec/ceps/cep-XXXX-model-engine-descriptors.md>` specifies the
portable behavior, and the {download}`draft pointer CEP <../spec/ceps/cep-XXXX-model-pointer-files.md>` defines
`engine_args` and `source_purl`.

#### Core and engine version skew

The conda plugin uses `conda-model-core` from its **host** environment, while the descriptor, engine and
adapter are in the target prefix. `cm` uses its own installed copy. The table describes the
checked-in engines, not arbitrary future engines. "Old" means the unreleased core from before
descriptor-driven dispatch: its v1 validator ignores `run`, `chat`, and `module`, and its run/chat
dispatch is keyed by engine name. "New" means the descriptor-driven core and descriptors with these
extensions. Tests exercise both frontends of the new core with old and new descriptors, stubbing
inference. The old-core column is no longer tested, and a skew test against the first public
release will replace it.

| Task and verb | New core + old descriptor | New core + new descriptor | Old core + either descriptor |
|---|---|---|---|
| Text generation `run` | Upgrade engine: run metadata absent | Declared mode runs | Known engine's hardcoded handler runs |
| Text generation `chat` | Upgrade engine: metadata absent | Declared REPL runs; otherwise no REPL | Known llama.cpp/MLX REPL; otherwise no REPL |
| Text generation `serve` | Existing serve entry works | Existing serve entry works | Existing serve entry works |
| Decision `run` / `decide` | Upgrade engine: run metadata absent | Declared mode runs when supported; forge llama.cpp has no decision path | Known engine's hardcoded handler runs |
| Decision `serve` | Upgrade engine: safety metadata absent | Declared path runs with its safety checks; forge llama.cpp has no decision path | Descriptor serve path runs; only the named llama.cpp engine receives the old GGUF guard |
| Speech, vision, image `run` | Upgrade engine: run metadata absent | Declared mode runs; `cm` directs speech/vision to the plugin | Known engine's hardcoded handler runs; same `cm` limitation |
| Speech, vision, image `chat` / `serve` | No chat or serve path | No chat or serve path | No chat or serve path |
| Embedding / ONNX `run` | Upgrade engine: metadata absent | No declared run path | Solve-only; no handler |
| Embedding / ONNX `chat` / `serve` | No chat or serve path, or upgrade when text chat metadata is absent | No chat or serve path | No chat or serve path |

A missing `run` extension is ambiguous even for a solve-only engine, so the new core gives an
upgrade instruction rather than assuming it has no handler. The current ONNX descriptor explicitly
uses an empty `run` map to declare no run path. For text chat, absence of both `run` and `chat`
likewise gives an upgrade instruction; a present `run` map without a chat entry means no REPL.
Non-decision `serve` needs no extension metadata. Decision serve compatibility checks run when
resolving serve capability, before weight materialization or launch; incompatible entries are errors
rather than advertised capabilities.

The old validator accepts the new fields, but ignores their meaning. Consequently old clients can
silently use hardcoded handlers instead of a newer descriptor's declared modes, and do not enforce
new decision serve checks; their behavior is not a safety guarantee for new or renamed engines.
In particular, an old host core can attempt decision `run` on the forge llama.cpp engine even
though its descriptor omits that capability. This omission is not a solve-time guarantee: manually
installing a main-only decision pointer beside the forge engine remains unsupported. Upgrade the host
core and plugin together, as well as the target engine, before relying on those checks. Unknown
modes or schema versions rejected by
the new core give a reinstall hint and an
instruction to upgrade `conda-model-core` in the frontend environment. A future field unknown to an older core may instead
be ignored; a new capability requiring enforcement needs explicit version coordination. These results
alone do not justify widening the `conda-model-core` pins or deciding a descriptor version bump.

Descriptor v1 remains provisional for the portable serve contract. Revisit a versioned capability or
compatibility path if third-party clients must serve decisions from older descriptors.

### Materialization and failures

Explicit `fetch`, `run`, `chat`, `serve`, and `decide` operations are strict. They succeed only after every
declared file exists as a regular file and matches its declared size and SHA-256 digest. Existing
environment files and shared cache entries are checked before use. A failed download, integrity
check, or filesystem operation prints one diagnostic to stderr and exits with status 1. Invocation
errors exit with status 2. Engine exit codes are forwarded after materialization succeeds.

Model weights are lazy by default: installing a normal model package installs only its pointer, not
its weights. They materialize on first `run`, `chat`, `serve`, or `decide`, or through explicit
`fetch`. The conda plugin prefetches during installation only when `CONDA_MODEL_PREFETCH` is exactly
`"1"`; unset or any other value keeps prefetch off. Conda offline mode skips prefetch even with opt-in.
Prefetch is a best-effort optimization: its failures never abort installation. The next explicit
`fetch` or inference operation retries and reports the failure.

Without opt-in, online, non-quiet installs may print an advisory notice for models with pending
weights. The notice checks file type and size without hashing cached blobs; verification still
happens before use. The
{download}`draft weights-client-behavior CEP <../spec/ceps/cep-XXXX-model-weights-client-behavior.md>`
specifies lazy installation, opt-in prefetch, verification, cache ownership, and cleanup.

Downloads use unique staging files and are published atomically. Concurrent downloads of the same
digest converge on one verified cache entry. Completed files from a partial multi-file download stay
in place for the next retry, but the model is never launched until every file verifies. A small
per-file ownership receipt lets cleanup recognize materialized copies when the cache is on another
filesystem and hardlinking is unavailable. Installed package records take precedence over those
receipts and cache hardlinks: cleanup preserves a path tracked in `conda-meta` and discards any stale
receipt. If package ownership metadata cannot be read safely, environment cleanup retains the
file instead of guessing.

Cache cleanup removes only unreferenced digest-named files from a cache carrying the conda-model
ownership marker. An unmarked nonempty cache override is not adopted or cleaned. `conda model list`
and `info` avoid hashing multi-gigabyte files. Their `present` status means every declared file is a
regular file of the expected size. `fetch` always performs the full digest check; launch operations
perform it unless a verification stamp proves the file unchanged (below). An explicit
`CONDA_MODEL_CACHE` may be shared by unrelated roots, so automatic cleanup never deletes its cache
blobs. The user who configured that location manages its retention.

### Verification stamps

Hashing every file on every launch costs seconds for a 2 GB model and minutes for a 140 GB one. So
after a file verifies in full, `conda-model-core` records a stamp at
`<cache>/verified/<sha256>-<st_dev>-<st_ino>.json` holding the file's size, `mtime_ns`, and
`ctime_ns`. A later `run`, `chat`, or `serve` (and `python -m conda_model_core.ensure`) skips the
hash when the file is the same inode with the same size and times. The stamp is keyed on the inode:
an environment hardlink shares its cache blob's stamp, and a copied file gets its own. Publishing a
fetched file records its stamp, so the first run after a download does not hash it again. The file
is stamped only after the atomic rename, because the rename itself moves ctime.

Why that is sound: on POSIX a user cannot set ctime. Any write, truncate, `chmod`, `utime`, link,
unlink, or rename moves it, so content cannot change without invalidating the stamp. Hardlinking a
blob into a new environment therefore costs one re-hash. The stamps live in the same user-writable
cache as the blobs, so they add no new trust boundary: anyone who could forge a stamp could equally
replace the blob. A stamp cannot catch silent media corruption that leaves the inode untouched.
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
and is marked `.complete` only after AirLLM's load returns cleanly; a partial split is discarded and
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

## 3. The run verb — orchestration, not inference

conda-model does not reimplement inference. Generation is the engine's own binary (`llama-run`,
`mlx_lm`, `whisper.cpp`, …). The one gap is that those binaries want a weights *path*, not a model
*name*. `conda model run` closes exactly that gap:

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
| `list`  | installed model names; `--json` emits the local inventory   |
| `info`  | pretty-print the pointer                                    |
| `fetch` | prefetch + verify weights now (all installed, or named)     |
| `search`| discover installable models in the configured channels     |

See the [installed-model inventory reference](reference/commands.md#installed-model-inventory) for
`cm list [--json]`, `conda model list --json`, and the version-1 JSON fields.

`serve` speaks the protocol of the engine's own server: OpenAI-compatible for text generation, the
`/v1/systemone` contract for decision models. Supported speech, vision and
text-to-image tasks are runnable through `run` and return a "no serve path" message.

The supported command matrix is explicit:

| task                   | engine                  | `run` | `chat` | `serve` |
|------------------------|-------------------------|-------|--------|---------|
| text-generation        | `llamacpp-engine`       | yes   | yes    | yes     |
| text-generation        | `mlx-engine`            | yes   | yes    | yes     |
| text-generation        | `vllm-engine`           | yes   | no     | yes     |
| text-generation        | `airllm-engine`         | yes   | no     | no      |
| decision               | `llamacpp-engine`²      | yes¹  | no     | yes     |
| decision               | `laya-engine` (interim) | yes¹  | no     | yes     |
| speech-to-text         | `whispercpp-engine`     | yes   | no     | no      |
| image-text-to-text     | `llamacpp-engine`       | yes   | no     | no      |
| text-to-image          | `diffusers-engine`      | yes³  | no     | no      |
| embedding              | `llamacpp-engine`       | no    | no     | no      |
| text-generation        | `onnx-engine`           | no    | no     | no      |

¹ `run` on a decision model takes the same arguments as `decide`.
² GGUF decision models, main channel only (`llama.cpp` 0.6.0 on `pkgs/main`).
³ `run` writes one PNG (`-o out.png`, default `./<model>-<UTC time>-<seed>.png`) and prints its
path; `-- --seed N --steps N --width W --height H --guidance G` override the pointer's
`generation` defaults.

Embedding and ONNX packages are solve-only in this POC. An unlisted task and engine pair is refused
without materializing weights or selecting a replacement engine.

`doc-summarizer` reads the same pointer and calls the llama.cpp dispatcher in `conda-model-core` on **stock conda, with
no plugin**. The run verb is a convenience for running by name, not a dependency of the design.

### The decision task

A decision model reads a *state* (text, or a JSON object/array) and answers typed questions in one
forward pass: `choice` (which option), `score` (where on ordered levels), and `noul` (is this
statement true). Every answer is a calibrated probability distribution; nothing is generated.

```console
$ conda model decide laya-en-421m "Customer: I was charged twice and nobody answers the phone." \
    --choice department=billing,technical,shipping --noul "refund=The customer wants a refund."
✓ laya-en-421m  2 questions answered in 6s
QUESTION    ANSWER   CONFIDENCE  PROBABILITIES
department  billing  0.98        billing=0.98 shipping=0.01 technical=0.00
refund      true     0.81        true=0.81 false=0.19
```

The state may also be `@file` or `-` (stdin). `--score ID=low,mid,high` asks for a level,
`--ask ID="…"` sets a question's instructions (default: its ID), `--questions FILE` supplies a full
systemone `questions` object, and `--json` prints the raw response. `cm decide` takes the same
arguments.

The hand-off keeps the contract in `conda-model-core` and the engine code out of it. Both engines share
the first and last steps:

1. `conda_model_core.decision` builds and validates the request (per type: 1–255 choice options,
   at least two score levels, optional `true`/`false` noul criteria) and checks it against the
   engine's caps (`decision.limits_for`: llama.cpp takes at most 10 score levels) **before** the
   weights are materialized, so a typo costs no download.
2. The engine answers (below).
3. `conda-model-core` checks that every question is answered with its type's fields, then prints the
   table (or the JSON) on stdout, after a `✓ <model>  N questions answered in Xs` line on stderr.

Both engines report failures with the same typed errors, which `cm` and `conda model` print with
the same exit codes: `DecisionRequestError` (exit 2), and `DecisionEngineError` or
`DecisionResponseError` (exit 1).

#### On llama.cpp: a temporary `llama-server`

llama.cpp has no one-shot decision CLI. Its `llama-server` (0.6.0 and later) answers the 
`POST /v1/systemone` contract itself, so `dispatch._run_llamacpp_decision` (with
`conda_model_core/llama_server.py`) runs one for the length of a single decision:

1. Before `serve` starts llama-server, and before `decide` starts its temporary server, a guard reads
   the GGUF header and cross-checks the pointer. A file without `<arch>.decision.type` is not a
   decision model and is refused. The pointer's `engine_args` must contain `--ctx-size N`, where N is
   no greater than the header context. For the `laya` and `clef` types, `--batch-size` and `--ubatch-size` must also
   equal N so the whole prompt fits in one micro-batch; decoder types such as Kev and lev do not
   require those flags. The guard checks their short and underscore aliases as the same options,
   rejecting duplicates. Pointer arguments use a small validated llama-server option vocabulary;
   the decision descriptor may additionally set validated execution options, but not model, context,
   or    batch options; native decision auth, if present, must use `--api-key`. Unknown options fail closed.
   Native arguments after `--` are user overrides and are not subject to that guard. A violation raises
   a typed error naming the pointer.
2. It starts `llama-server -m <gguf> --host 127.0.0.1 --port <free port>` plus the pointer's
   `engine_args` and any native flags after `--`, with the server's log in a temp file, and polls
   `/health`. The pointer is the launch source of truth: the header remains a correctness guard and
   an input to the [authoring helper](package-authoring.md#author-a-model-pointer), never a source of
   derived launch argv. Meanwhile `conda-model-core` draws the same status line as the Laya adapter (on a
   terminal only); `--verbose` shows the server's own log instead.
3. It POSTs the request in the shape llama-server requires (`decision.systemone_body`): list-shaped
   `choice` criteria become an object, and `noul` criteria keys are lowercased. Validation has
   already refused, for every engine, `noul` keys that differ only in case (`true` and `TRUE`), so
   lowercasing never drops a description. It keeps the original request to validate the answer.
   Both requests bypass any `HTTP_PROXY`/`HTTPS_PROXY`, since the server is always on loopback.
4. It always stops the server, including on errors and Ctrl-C. A 400 becomes a request error with
   the server's message; a 501, a failed start or a crash becomes an engine error that quotes the
   end of the server's log.

`conda model serve` on a GGUF decision model runs the same `llama-server` with the same pointer
`engine_args` in the foreground, so `/v1/systemone` (and `/health`) are llama.cpp's own,
and clients send llama-server's request shape. It is narrower than Laya's app: `choice` criteria
must be an object, `noul` criteria keys must be exactly `"true"`/`"false"`, a `score` question takes
2–10 levels, and there is no `/v1/systemone/batch`, `option_order` or `labels`. That is why
`laya-en-421m`'s GGUF builds are opt-in and its default is still the interim build. llama-server
answers a `noul` question with its probability only; the table shows `|2p - 1|` as its confidence.

#### On the interim Laya engine

1. The generic Python adapter runner selects `conda_model_laya` from the descriptor and invokes the
   target environment's Python as `python -I -m conda_model_laya decide <prefix> <weights>`, with the
   request as JSON on stdin. The adapter, installed by `laya-engine`, answers with the response as
   JSON on stdout and draws its status line on stderr. When the adapter fails it prints its own reason
   and exits non-zero; `conda-model-core` then raises an engine error naming the exit status.

Laya loads a checkpoint *directory* (`model.safetensors`, `rl_agent_config.json`, `tokenizer/`,
`encoder/`) and silently downloads a base encoder from the Hub when part of it is missing. The
weights are materialized flat, so the adapter builds the tree from the pointer's `layout` in a
private temp dir (`conda-model-laya-*`) by symlinking each verified file (hardlinks on Windows
without the symlink privilege; it never copies). It runs Laya with `HF_HUB_OFFLINE=1`, and removes
the tree when it exits, including on SIGINT/SIGTERM. A tree left by a crash is deleted on a later
start once it is a day old, unless its owner still holds the tree's lock. On Windows such a tree
pins the cache blobs it hardlinks until then.

`conda model serve laya-en-421m` runs laya's own FastAPI app (`POST /v1/systemone`,
`POST /v1/systemone/batch`, `GET /health`; `--api-key` enables bearer auth) on that tree. Laya's
router can route a request to its `multilingual` or `typed-decisions` checkpoints, which this
package does not ship, so the adapter pins every request to the installed English checkpoint and
answers any other `model` or `task` with HTTP 422.

## Where the code lives, and the plugin/core split

The dispatch logic lives in a conda-free package, `conda-model-core`
(`runtime/conda_model_core/`), so it can't drift between conda and pixi:

- `dispatch.py` — descriptor-selected built-in and Python-adapter `run`/`chat`/`decide` hand-off,
  and descriptor-driven `serve`.
- `engine_descriptor.py` — schema-v1 descriptor validation, secure loading, and task selection.
- `decision.py` — the decision request/response contract and its shared CLI arguments.
- `llama_server.py` — the GGUF decision header guard and the temporary `llama-server` used by
  `decide` on llama.cpp.
- `ensure.py` — lazy, idempotent weight materialization (check-first).
- `inventory.py` — versioned local model inventory, including descriptor serve metadata and
  installed-package GPU-memory floors.
- `fetch.py` — streaming download + sha256 verify + atomic move.
- `paths.py` — resolves the shared cache and env-local weight paths, and names the files in a
  derived layer-shard directory (the contract shared with the AirLLM adapter).
- `exceptions.py` — public pointer, materialization, disk-space, descriptor, and decision errors.
- `gc.py` — ownership-checked cache cleanup, including derived layer shards.

Adapters and applications depend on `conda-model-core >=0.2,<0.3` and import these names, which stay
stable within the 0.2 series: `ensure.load_pointer`, `ensure.validate_layout`, `ensure_weights`, the
classes in `exceptions`, `progress.StatusLine` and `fmt_elapsed`, `dispatch.verbose_enabled`,
`dispatch.MSG_PREFIX_ENV` and `dispatch._run_llamacpp`, `decision.validate_request`, the AirLLM
layer-shard names in `paths`, and the `cli` entry point. Everything else may change in a patch
release. A documented API will replace this list.

The AirLLM adapter, `conda-model-airllm` (`engines/airllm/conda_model_airllm/`), is a separate
package that only AirLLM environments install: `layer_shards.py` produces the derived split and
`driver.py` loads and generates with AirLLM. `conda-model-core` reads the installed pointer and invokes its
module with the target Python as `python -I -m conda_model_airllm`. The Laya adapter,
`conda-model-laya` (`engines/laya/conda_model_laya/`), follows the same layout: `layout.py` builds
the temp checkpoint tree, `driver.py` loads Laya and builds the pinned router, and `conda-model-core`
invokes `python -I -m conda_model_laya`. The diffusers adapter, `conda-model-diffusers`
(`engines/diffusers/conda_model_diffusers/`), is the same shape for a standard engine: `layout.py`
builds the pipeline tree and refuses any `model_index.json` component that is not a diffusers or
transformers class, `generation.py` validates the request against the pointer's `generation`
defaults, and `driver.py` loads the stock pipeline hard-offline and writes the PNG. `conda-model-core`
invokes `python -I -m conda_model_diffusers`. No adapter exposes a public engine command.
- `cli.py` / `bin/cm` — the manager-neutral front end, activation-independent.

The plugin (`plugin/conda_model/`) supports conda 25.5 or newer and Python 3.10 or newer. Its
entry-point keeps conda-model implementation imports inside hook functions and actions. Each hook
loads its public payload from `conda.plugins.types` and imports only the implementation it needs:

- `conda_virtual_packages` → `CondaVirtualPackage` → exports `__gpu_mem` (`gpu_mem.py`).
- `conda_post_solves` → `CondaPostSolve` → compatibility VRAM refusal (`vram_gate.py`).
- `conda_subcommands` → `CondaSubcommand` → the `conda model` verb (`subcommand.py`).
- `conda_pre_transaction_actions` → `CondaPreTransactionAction` → lazy-weight notices by default;
  best-effort prefetch only with `CONDA_MODEL_PREFETCH=1`, skipped offline (`prefetch.py`).
- `conda_post_commands` → `CondaPostCommand` → automatic cache GC (`gc.py`).

`__gpu_mem` comes from NVML on NVIDIA systems and native Metal on Apple Silicon. If neither detector
reports a value, the virtual package is absent and the compatibility gate proceeds. When it is
present, conda-libmamba-solver 26.7 and newer enforce model constraints natively. Solver releases
before 26.7 and the classic solver use the post-solve compatibility check. Every linked model is
checked against its new floor, including same-name updates.

Dispatch always uses the pointer's explicit `engine`. It never chooses a replacement. `run`, `chat`,
and `decide` select supported task modes from the descriptor; `serve` requires an entry exactly
matching the pointer's task and, for decisions, the additional safety metadata described above.

Every engine package depends on `conda-model-core`, so the dispatch code is always importable
whether or not the plugin is installed. That's what lets the exact same packages run under
[pixi with no plugin](pixi.md).
