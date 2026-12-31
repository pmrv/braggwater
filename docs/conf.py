"""Sphinx configuration."""
import re
from pathlib import Path

HERE = Path(__file__).parent
project = "Bragg Water"
copyright = "2026, Marvin Poul"
author = "Marvin Poul"
release = re.search(r'__version__ = "(.*)"', (HERE.parent / "src/braggwater/__init__.py").read_text())[1]

extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.viewcode"]
myst_heading_anchors = 3
autodoc_member_order = "bysource"

html_theme = "shibuya"
html_title = "Bragg Water"
html_css_files = ["pages.css"]
html_static_path = ["_static"]
exclude_patterns = ["_build", "_extra"]

# the benchmark report and the films, as /pages/benchmark/ and /pages/films/
html_extra_path = ["_extra"]


def plain(app, what, name, obj, options, lines):
    """Docstrings are aligned plain text, so show them as such."""
    if any(lines):
        lines[:] = [".. code-block:: text", "", *("   " + x for x in lines), ""]


def setup(app):
    app.connect("autodoc-process-docstring", plain)
