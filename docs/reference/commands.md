# Commands and environments

The `conda model` plugin is optional and runs in the environment where conda itself is installed,
usually base. Select the target environment with `-n` or `-p`. The plugin runs the same
`conda-model-core` code as `cm` and packaged applications.

| Task | With the plugin | Without the plugin, in the target environment |
|---|---|---|
| Discover available models | `conda model search -c modelconda` | Inspect channel packages with the package manager |
| Select and install a GGUF model | `conda model install -n qwen -c modelconda qwen2.5-0.5b --format gguf --quant q4_k_m` | Install the corresponding package build and format mutex |
| List installed models | `conda model list -n qwen` | `cm list` |
| Emit the JSON inventory | `conda model list -n qwen --json` | `cm list --json` |
| Inspect a pointer | `conda model info -n qwen qwen2.5-0.5b` | Read the installed `conda-model.json` |
| Fetch and verify weights | `conda model fetch -n qwen qwen2.5-0.5b` | `cm fetch qwen2.5-0.5b` |
| Run one prompt | `conda model run -n qwen qwen2.5-0.5b "Hello"` | `cm run qwen2.5-0.5b "Hello"` |
| Ask a decision model | `conda model decide -n laya laya-en-421m "I was charged twice" --choice department=billing,technical,shipping` | `cm decide laya-en-421m "I was charged twice" --choice department=billing,technical,shipping` |

The install command assumes conda-forge is your configured channel, as with Miniforge. The
`modelconda` channel is built against conda-forge, so don't mix it with defaults. If your conda uses
defaults, add `--override-channels -c modelconda -c conda-forge`, as
[your first model](https://modelconda.github.io/tutorials/first-model/) explains.

`conda model install` adds a model to an environment that already exists, so create it first. It
turns `--format` and `--quant` into ordinary package specifications for conda's solver.

Installing a model adds its pointer but doesn't download the weights. Use `conda model fetch` or
`cm fetch` to download and verify them. Otherwise the first `run`, `chat`, `serve`, or `decide`
downloads them.

With the conda plugin, `CONDA_MODEL_PREFETCH=1` turns on fetching at install time. Only the exact
value `"1"` turns it on. conda's offline mode skips it. A failed prefetch doesn't fail the
installation, but an explicit `fetch` or a run still reports every failure.

## Installed-model inventory

`cm list` lists the models installed in the environment that contains `cm`. Add `--json` for output
that scripts can read. With the plugin, use `conda model list --json` and select the environment with
`-n` or `-p`. The JSON inventory is a conda-model format. It isn't a CEP or a standard other clients
share.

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

`interface` is null when the pointer doesn't set it. `weights_path` is the absolute path to the
weight file or directory, or an empty string for a solve-only pointer. `weights_present` checks that
every declared file exists as a regular file of the expected size. The inventory never downloads or
hashes weights. `size_bytes` is the total of the declared file sizes, and `engine_args` is the
pointer's array, or an empty array. `serve` holds the `protocol` and `endpoint` of the selected
descriptor entry, or is null when the engine can't serve that task. If a decision model's serve
entry is incompatible, the inventory fails with an instruction to upgrade or reinstall, so it never
lists an endpoint that wouldn't work.

`gpu_mem_floor` is the highest `__gpu_mem >=N` floor, in whole GiB, declared by the model's
installed package or its engine's package, or null when neither declares one. It's the floor the
solver checks. It doesn't measure free memory or estimate performance.

Applications such as `doc-summarizer` don't need conda or the plugin in their environment.

See [architecture](https://modelconda.github.io/explanation/architecture/),
[your first application](https://modelconda.github.io/examples/tutorials/first-application/), and
[workspace tasks](https://modelconda.github.io/examples/how-to/use-workspaces/) for complete workflows.
