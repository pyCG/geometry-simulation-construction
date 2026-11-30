"""Writes notebooks/slab_comparison.ipynb: the heading, the setup cell and the tabbed page of slab_app."""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "..", "notebooks", "slab_comparison.ipynb")
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
M(r"""# From an RC slab to its waterbomb equivalents"""),
C("""import sys
sys.path.insert(0, "../scripts")
import slab_steps as steps
from slab_app import SlabApp

RECALCULATE = False   # True computes the Pareto search and the validation again, about 0h15m40s
steps.compute(RECALCULATE)"""),
C("SlabApp()"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, PATH)
print(PATH)
