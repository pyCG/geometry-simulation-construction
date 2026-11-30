"""slab_cframe/registry.py - the AppFrame navigation of the slab comparison.

  Part 1 - RC slab          1-1  the RC slab of the floor of a run and the design moment
  Part 2 - Waterbomb floor  2-1  the designs of a run against the RC slab, one picked
  Part 3 - Runs             3-1  the runs list   3-2  two or more runs compared
"""
from __future__ import annotations

from pathlib import Path

from cframe import ChapterSpec, EducationalSpec, ModelEntry, PartSpec

from slab_cframe.nodes import CompareNode, DesignsNode, RCSlabNode, RunsNode

_CONTENT = Path(__file__).parent / "content"


def _learn(name: str) -> EducationalSpec:
    return EducationalSpec(read_learn=str(_CONTENT / f"{name}.md"))


PARTS: list[PartSpec] = [
    PartSpec(label="Part 1 — RC slab", about="The reference: a one-way RC slab of the floor, designed to EN 1992-1-1 for the same load.", chapters=[
        ChapterSpec(key="1-1", title="RC slab and design moment", expanded=True, educational=_learn("rc"),
                    about="The RC slab of the floor of a run: its M-k, the imposed load against the deflection, the moments along the span.",
                    models=[ModelEntry(key="rc", title="RC slab", node_cls=RCSlabNode)]),
    ]),
    PartSpec(label="Part 2 — Waterbomb floor", about="The bolted waterbomb assemblies a search found for the same floor and load.", chapters=[
        ChapterSpec(key="2-1", title="Designs against the RC slab", educational=_learn("designs"),
                    about="Every stored design of a run, the admissible ones and their Pareto front against the RC slab; a click picks one.",
                    models=[ModelEntry(key="designs", title="Designs", node_cls=DesignsNode)]),
    ]),
    PartSpec(label="Part 3 — Runs", about="The searches, each kept with its inputs, and their comparison.", chapters=[
        ChapterSpec(key="3-1", title="Runs", educational=_learn("runs"),
                    about="The runs list: rename a run, run it again, stop it, or start a run of another span.",
                    models=[ModelEntry(key="runs", title="Runs", node_cls=RunsNode)]),
        ChapterSpec(key="3-2", title="Compare runs", educational=_learn("compare"),
                    about="Two or more runs side by side: fronts, carbon, cost, mass, utilisation and capacity against the RC slab.",
                    models=[ModelEntry(key="compare", title="Compare", node_cls=CompareNode)]),
    ]),
]
