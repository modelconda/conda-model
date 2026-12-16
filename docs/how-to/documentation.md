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

Install [VHS](https://github.com/charmbracelet/vhs) and its `ffmpeg` and `ttyd`
prerequisites using your native tooling. Recording runs on Bash on Apple Silicon
for the checked-in workspace example. Git tracks the tape sources. Generated
media and environments stay local unless a recording is explicitly included for
review.

```bash
pixi run --locked --environment workspace bash demos/demo.sh prepare
vhs demos/application.tape
vhs demos/workspace.tape
pixi run --locked --environment docs docs
```

Preparation creates the demo application prefix, a separate model target for the
`conda model` recording, and the example workspace.
It downloads and verifies the Qwen weight before recording. Tapes execute the
commands and capture their output. Generated GIF
files are placed in `demos/generated/`. Keep a text walkthrough available when
recordings have not been generated.
The docs build embeds the reviewed GIF snapshots in `demos/recordings/`, including
in the PR's downloadable preview. CI does not fetch
weights or regenerate recordings. After recording, review the GIFs and copy them
from `demos/generated/` to `demos/recordings/` to update the snapshots. Do not
use VHS's public publishing command for this internal project.

Recordings are generated on osx-arm64 from source commit `1633433`
with the documentation changes in this checkout, conda-workspaces 0.11.0,
`doc-summarizer` 2.1.0 `py_8`, `conda-model-core` 0.1.0 `py_7`, and llama.cpp
0.3.0.10760. The current native runtime can include its banner and timing output
alongside the summary, which remains visible in the recordings.
As in conda-workspaces, setup is hidden and the visible tape shows individual
commands, explanatory comments, and pauses. A hidden output filter replaces the
checkout path with `<checkout>` to avoid exposing personal filesystem locations.

## Private GitHub Pages

The organization's plan permits private Pages sites, including this
internal repository. **Repository visibility alone does not protect a Pages
site.** A repository administrator, maintainer, or someone with permission to
manage Pages settings must enable Pages with private visibility and GitHub Actions
as the source. Ask Ken to configure this or grant that permission in the docs PR.

The docs workflow builds on PRs and uploads a `docs-preview` ZIP containing the
site and the reviewed recordings. Download it from the PR's Documentation run,
extract it, and serve the extracted directory with `python -m http.server 8000`.
Open `http://127.0.0.1:8000/` to review the docs and diagrams in a browser. It deploys
from `main` only when the existing Pages site's API reports `public: false`.
The workflow does not enable Pages. Until someone configures it, you can review
the build artifact and deployment is skipped.

Before relying on the hosted site, check it with an authorized reader and with
an anonymous browser. Only readers permitted by GitHub's private Pages access
control should see the docs. Private sites use a GitHub-assigned hostname, not
necessarily `modelconda.org/conda-model/`.
