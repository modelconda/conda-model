# Commands and environments

The optional `conda model` plugin runs in the conda host. Select the target
environment with `-p` or `-n`. The plugin calls the same runtime as `cm` and
packaged applications.

| Task | Host-plugin command | Plugin-free equivalent in the target environment |
|---|---|---|
| Discover available models | `conda model search -c ./channel` | Inspect channel packages with the package manager |
| Select and install a GGUF model | `conda model install -p ./demos/.env/model qwen2.5-0.5b --format gguf --quant q4_k_m -c ./channel` | Install the corresponding package build and format mutex |
| List installed models | `conda model list -p ./demos/.env/model` | Inspect the installed pointer directories or package records |
| Inspect a pointer | `conda model info -p ./demos/.env/model qwen2.5-0.5b` | Read the installed `conda-model.json` |
| Fetch and verify weights | `conda model fetch -p ./demos/.env/model qwen2.5-0.5b` | `cm fetch qwen2.5-0.5b` |
| Run one prompt | `conda model run -p ./demos/.env/model qwen2.5-0.5b "Hello"` | `cm run qwen2.5-0.5b "Hello"` |
| Ask a decision model | `conda model decide -p ./demos/.env/model laya-en-421m "I was charged twice" --choice department=billing,technical,shipping` | `cm decide laya-en-421m "I was charged twice" --choice department=billing,technical,shipping` |

Installation must use the project's own channel and exactly one approved runtime
ecosystem. The shortened install command in this table is a syntax reference,
not a substitute for the complete channel flags in
[your first model](../tutorials/first-model.md).

`conda model install` adds a model to an existing environment. Create the target
first. It translates format and quantization options into ordinary package
specifications for conda's solver.

Applications such as `doc-summarizer` do not require conda or the model plugin
inside their environment. The tutorial's tooling host uses the editable plugin
from this checkout because the project is not released.

See [architecture](../explanation/architecture.md),
[your first application](../tutorials/first-application.md), and
[workspace tasks](../how-to/use-workspaces.md) for complete workflows.
