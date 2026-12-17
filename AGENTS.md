# AGENTS.md

Guidance for AI agents working in this repository.

## What lives here

`src/conda_model/` is the `conda-model` conda plugin. It depends on `conda-model-core` (import
`conda_model_core`, command `cm`), which lives in `modelconda/conda-model-core` together with the
pointer and engine descriptor JSON Schemas. The version comes from the git tag through
setuptools-scm. Recipes for every package, including these two, live in `modelconda/recipes`.

## Dependencies point one way

Adapters, applications, and the plugin import `conda-model-core`. It never imports them. It finds
engine adapters through installed engine descriptors and runs them as `python -I -m <module>` in the
target environment, so adapter code stays out of this repository.

`conda-model-core` must not import conda. The plugin may.

## Stable names in 0.2

Adapters and applications depend on `conda-model-core >=0.2,<0.3` and import the names listed in
[how it works](docs/how-it-works.md#where-the-code-lives-and-the-plugincore-split). Keep them
working for every 0.2 release. Anything else may change in a patch release. A breaking change to
one of them needs a new minor series, and the recipes repository then bumps the range in every
recipe that carries it.

## Tests

Client tests read fixtures from `tests/fixtures/`, never from a recipe tree. The recipes
repository validates every real pointer and descriptor against the released core, so a copied
fixture that drifts from its recipe is caught there.

Run `pixi run --locked --environment dev check` before every commit.

## Safety rules that do not change

- A pointer for a format that a Python engine loads (`safetensors`, `diffusers`) may not list `.py`
  files. The validator rejects them, so `trust_remote_code` can never run pointer content.
- Weights are verified against the pinned size and SHA-256 before an engine sees them.
- Cache cleanup only touches directories with a valid ownership marker.
