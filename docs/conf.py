"""Documentation for the checked-in model packaging proof of concept."""

from pathlib import Path

project = html_title = "conda-model"
extensions = [
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxcontrib.mermaid",
]
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "tasklist",
    "substitution",
]
myst_heading_anchors = 4
html_theme = "shibuya"
html_static_path = ["_static"]
templates_path = ["_templates"]
mermaid_use_local = "mermaid/mermaid.esm.min.mjs"
mermaid_init_config = {"startOnLoad": False, "securityLevel": "strict"}
exclude_patterns = ["_build", "research", "node_modules", "_static", "_templates"]

# ponytail: use reviewed GIFs instead of regenerating inference recordings in CI.
recordings = Path(__file__).resolve().parents[1] / "demos" / "recordings"
html_extra_path = [str(recordings)] if recordings.is_dir() else []
myst_substitutions = {
    f"{name}_demo": (
        f'<a href="../../{name}.gif"><img alt="{name.title()} terminal demo. '
        f'Follow the commands in the text walkthrough below." '
        f'style="width:100%" src="../../{name}.gif" loading="lazy"></a>'
        if (recordings / f"{name}.gif").is_file()
        else "The optional recording can be generated locally using the documentation guide."
    )
    for name in ("application", "workspace")
}
html_theme_options = {
    "accent_color": "green",
    "globaltoc_expand_depth": 1,
    "show_ai_links": False,
}
html_sidebars = {"**": ["sidebars/localtoc.html", "sidebars/edit-this-page.html"]}
html_context = {
    "source_type": "github",
    "source_user": "modelconda",
    "source_repo": "conda-model-poc",
    "source_version": "main",
    "source_docs_path": "/docs/",
}
