"""The notebook runs from start to end. It contains its own checks against the published example."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

NOTEBOOK = Path(__file__).parents[1] / "examples" / "getting_started.ipynb"


def test_the_notebook_runs(monkeypatch):
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", plt.close)
    monkeypatch.chdir(NOTEBOOK.parent)  # it reads the data card
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    namespace = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), namespace)
    assert namespace["routing_solution"].route.distance == 36
