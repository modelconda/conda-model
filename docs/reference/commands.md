# Commands and environments

The optional `conda model` plugin runs in the conda host. Select the target
environment with `-p` or `-n`. The plugin calls the same `conda-model-core` code as `cm` and
packaged applications.

| Task | Host-plugin command | Plugin-free equivalent in the target environment |
|---|---|---|
| Discover available models | `conda model search -c modelconda` | Inspect channel packages with the package manager |
| Select and install a GGUF model | `conda model install -p ./demos/.env/model qwen2.5-0.5b --format gguf --quant q4_k_m -c modelconda -c conda-forge` | Install the corresponding package build and format mutex |
| List installed models | `conda model list -p ./demos/.env/model` | `cm list` |
| Emit the JSON inventory | `conda model list -p ./demos/.env/model --json` | `cm list --json` |
| Inspect a pointer | `conda model info -p ./demos/.env/model qwen2.5-0.5b` | Read the installed `conda-model.json` |
| Fetch and verify weights | `conda model fetch -p ./demos/.env/model qwen2.5-0.5b` | `cm fetch qwen2.5-0.5b` |
| Run one prompt | `conda model run -p ./demos/.env/model qwen2.5-0.5b "Hello"` | `cm run qwen2.5-0.5b "Hello"` |
| Ask a decision model | `conda model decide -p ./demos/.env/model laya-en-421m "I was charged twice" --choice department=billing,technical,shipping` | `cm decide laya-en-421m "I was charged twice" --choice department=billing,technical,shipping` |

Installation must use the project's own channel and exactly one approved runtime
ecosystem. The shortened install command in this table is a syntax reference,
not a substitute for the complete channel flags in
[your first model](https://modelconda.github.io/tutorials/first-model/).

`conda model install` adds a model to an existing environment. Create the target
first. It translates format and quantization options into ordinary package
specifications for conda's solver.

Installation is lazy by default: normal model packages add only pointers, not weight downloads.
Use `conda model fetch` (or `cm fetch`) to download and verify them explicitly; otherwise the first
`run`, `chat`, `serve`, or `decide` materializes them.

With the conda plugin, `CONDA_MODEL_PREFETCH=1` opts into install-time prefetch. Only the exact value
`"1"` enables it; unset or any other value means off. Conda offline mode skips prefetch even with
opt-in. Prefetch failures are nonfatal to installation; explicit `fetch` and inference operations
remain strict and report failures.

## Installed-model inventory

`cm list` lists models installed in the prefix containing `cm`; add `--json` for machine-readable
output. The plugin equivalent is `conda model list --json`, with the usual `-p` or `-n` target
selection. This JSON inventory is local tooling, not a CEP or a cross-client standard.

The version-1 document contains `inventory_version: 1` and a `models` array sorted by `model_id`.
Every model entry has the following fields:

```json
{
  "inventory_version": 1,
  "models": [
    {
      "model_id": "qwen2.5-0.5b",
      "format": "gguf",
      "quant": "q4_k_m",
      "engine": "llamacpp-engine",
      "task": "text-generation",
      "interface": null,
      "license": "Apache-2.0",
      "weights_path": "/opt/conda/envs/demo/share/conda-model/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf",
      "weights_present": false,
      "size_bytes": 491400032,
      "engine_args": [],
      "serve": {
        "protocol": "openai",
        "endpoint": "/v1"
      },
      "gpu_mem_floor": null
    }
  ]
}
```

`interface` is null when the pointer omits it. `weights_path` is the resolved absolute file or
directory path, or an empty string for a solve-only pointer. `weights_present` checks that every
declared file is a regular file of the expected size; inventory neither downloads nor hashes weights.
`size_bytes` is the sum of declared file sizes, and `engine_args` is the pointer array or an empty
array. `serve` contains the selected descriptor entry's `protocol` and `endpoint`, or is null when
that engine and task have no serve path. An incompatible decision serve entry fails the inventory
with an upgrade or reinstall instruction instead of advertising an unusable endpoint.

`gpu_mem_floor` is the maximum integer-GiB `__gpu_mem >=N` floor across the model's own installed
package record and its engine's record, or null when neither declares one. It reports the declared
solver floor, not measured free memory or a performance estimate.

Applications such as `doc-summarizer` do not require conda or the model plugin
inside their environment. The tutorial's tooling host uses the editable plugin
from this checkout because the project is not released.

See [architecture](https://modelconda.github.io/explanation/architecture/),
[your first application](https://modelconda.github.io/examples/tutorials/first-application/), and
[workspace tasks](https://modelconda.github.io/examples/how-to/use-workspaces/) for complete workflows.
