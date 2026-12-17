# conda-model

Install an AI model the way you install any other conda package. A model package ships a small
pointer to its weights, and the solver picks an inference engine and runtime that fit the model
and the machine. On first use the weights are downloaded and checked against the sizes and SHA-256
digests in the pointer.

This repository holds two Python packages:

- **`conda-model-core`** reads installed pointers, fetches and verifies weights, and hands off to the
  engine. Its `cm` command works under conda, pixi, mamba, and micromamba alike.
- **`conda-model`** is a conda plugin. It adds `conda model run`, `serve`, `decide`, `search`, and
  the other verbs, and reports GPU memory as the `__gpu_mem` virtual package so the solver can
  refuse builds that won't fit.

`schemas/` holds the JSON Schemas for model pointers and engine descriptors.

The engine, model, and application recipes live in
[modelconda/recipes](https://github.com/modelconda/recipes), and example applications in
[modelconda/examples](https://github.com/modelconda/examples).

## Use it

```console
$ conda install -n base -c modelconda -c conda-forge conda-model
$ conda create -n demo -c conda-forge python=3.13
$ conda model install -n demo qwen2.5-0.5b -c modelconda -c conda-forge
$ conda model run -n demo qwen2.5-0.5b "In one sentence, what is conda?"
```

Under pixi, add a model and run `cm`:

```console
$ pixi add qwen2.5-0.5b
$ pixi run cm run qwen2.5-0.5b "In one sentence, what is conda?"
```

The packages come from the `modelconda` channel on anaconda.org, which is built against
conda-forge. A pixi workspace needs both channels: `channels = ["modelconda", "conda-forge"]`.

## Develop

```bash
pixi run --locked --environment dev check
```

`check` runs Ruff, the format check, and the tests. `compat310` and `compat314` run the tests
against the oldest and newest supported Python and conda. Build the docs with
`pixi run --locked --environment docs docs`.

## Documentation

- [How it works](docs/how-it-works.md): the pointer, solver matching, materialization, and the
  hand-off to engines
- [Commands and environments](docs/reference/commands.md)
- [Using pixi](docs/pixi.md)
- [modelconda.org](https://modelconda.org/) for tutorials and the package catalog
