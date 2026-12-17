"""Zgradi in izvede notebook:  venv\\Scripts\\python build_notebook.py [--no-exec]"""
import sys, importlib
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

parts = ["nb_part1", "nb_part2", "nb_part3"]
cells = []
for p in parts:
    try:
        cells += importlib.import_module(p).cells
    except ModuleNotFoundError as e:
        if e.name != p:
            raise
nb = new_notebook()
nb.cells = [new_markdown_cell(c["src"]) if c["type"] == "markdown" else new_code_cell(c["src"]) for c in cells]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (venv)", "language": "python"}
if "--no-exec" not in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "Seminarska_naloga.ipynb")
print("OK:", len(nb.cells), "celic")
