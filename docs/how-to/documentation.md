# Build and host documentation

## Build locally

```bash
pixi run --locked --environment docs docs
```

Open `docs/_build/dirhtml/index.html`. Sphinx treats warnings as errors. The docs
environment does not install the editable `conda-model-core` or plugin. Shibuya, MyST,
sphinx-design, copybutton, and the Mermaid extension are documentation-only PyPI
dependencies. A locked npm dependency supplies Mermaid's local browser assets.
The site does not load diagrams from a CDN or send diagram content to a renderer.
External AI links, advertising widgets, and webfont requests are disabled.

Documentation follows [Diataxis](https://diataxis.fr/): tutorials teach a complete
workflow, how-to guides solve tasks, reference describes current behavior, and
explanation gives context. Keep leadership presentation plans and contribution
inventories separate from these project docs.

## Record terminal demos

conda-model has no terminal recordings. The tutorials that embed them live in
[modelconda/modelconda.github.io](https://github.com/modelconda/modelconda.github.io#record-the-terminal-demo)
and [modelconda/examples](https://github.com/modelconda/examples#record-the-terminal-demos), and each
README explains how to record them.
