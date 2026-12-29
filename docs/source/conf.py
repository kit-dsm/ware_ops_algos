import os
import sys
from pathlib import Path

import pypandoc


sys.path.insert(0, os.path.abspath("../../src"))
sys.path.insert(0, os.path.abspath(".."))
sys.path.insert(0, os.path.abspath("../../examples"))
pandoc_dir = os.path.dirname(pypandoc.get_pandoc_path())
os.environ["PATH"] = pandoc_dir + os.pathsep + os.environ.get("PATH", "")

project = "ware_ops_algos"
author = "Janik Bischoff"
release = "0.2.1"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
    "nbsphinx",
    "nbsphinx_link",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "_generated", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_static_path = ["_static"]
html_css_files = ["routing.css"]
html_title = "ware_ops_algos"
html_short_title = "ware_ops_algos"
html_logo = "_static/favicon.png"
html_favicon = "_static/favicon.svg"

nbsphinx_execute = "never"
napoleon_use_ivar = True
napoleon_attr_annotations = False

default_role = "code"
add_module_names = False

autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}


def _hide_arguments(app, what, name, obj, options, signature, return_annotation):
    if what == "class" and name.startswith((
            "ware_ops_algos.algorithms.routing.routing.",
            "ware_ops_algos.algorithms.algorithm_interfaces.", "ware_ops_algos.domain_models.")):
        return "", return_annotation


def setup(app):
    import make_drawings

    make_drawings.write(Path(__file__).parent / "_generated")
    app.connect("autodoc-process-signature", _hide_arguments)
