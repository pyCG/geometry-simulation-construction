### The runs

A run is one search with all its inputs, kept in `output/Slab_Comparison/runs/<id>/`. The same list is on the page of
`notebooks/slab_comparison.ipynb`; both read and write it.

- **Name** - every run is named from its floor, reinforcement and method; rename it here.
- **Run again / stop** - one run at a time, the others wait in the queue; the search uses every core.
- **New run** - the inputs of the selected run with another span $L_x = L_y$.
