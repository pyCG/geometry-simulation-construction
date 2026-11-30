"""The saved geometries of the Geometry tab (user, 19 Nov 2026: "a button to reset and set the geometry to default, and save
predefined geometries in a list, like WB1.0 and WB2.0"), one list per page:

sym     the forward page (waterbomb.symmetric.module_page): its own presets, 01_Symmetric_Waterbomb/presets/<name>.json, so the
        page on its own and its notebook list the same ones (WB2.0, WB1.0 seeded there);
finder  the backward page of the symmetric assembly (assembly_explorer): its inputs by id (L^A, h, e_x, e_y, the limits);
facade  the backward page of the façade (facade_page): its header (the façade, by id) and its module values.

The finder and the façade keep theirs in 14_Production/presets/geometry.json; WB1.0 and WB2.0 are seeded there from the forward
presets: the assembly box of the preset (module_page.solve, scope assembly) as L^A, its h, e_x, e_y, its counts and, for the façade,
its module (gamma in degrees, as that page takes it).
"""
from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path

from .paths import PROD

STORE = PROD / "presets" / "geometry.json"
PAGES = ("sym", "finder", "facade")
SEEDS = ("WB1.0", "WB2.0")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "").strip()).strip("_.") or "geometry"


def _load():
    return json.loads(STORE.read_text()) if STORE.exists() else {}


def _box(p):
    """The assembly box (L_x, L_y, L_z) of forward inputs p, as the forward page builds it."""
    from waterbomb.symmetric import module_page as mp
    q = dict(p, scope="assembly")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = mp.solve(q)["box"]
    return b[3] - b[0], b[4] - b[1], b[5] - b[2]


def _seed(page, p):
    L_x, L_y, L_z = (round(v, 1) for v in _box(p))
    if page == "finder":
        return dict(Lx=L_x, Ly=L_y, Lz=L_z, h=p["h"], ey0=p["e_y"], fixEx=True, ex=p["e_x"])
    head = dict(L_x=L_x, L_y=L_y, L_z=L_z, h=p["h"], e_x=p["e_x"], e_y=p["e_y"], n_x=int(p["n_x"]), n_y=int(p["n_y"]))
    vals = {k: float(p[k]) for k in ("a", "b", "e_x", "e_y", "h", "e_b", "d1", "d2", "d_b")}
    vals.update(gamma=math.degrees(float(p["gamma"])), n_x=int(p["n_x"]), n_y=int(p["n_y"]))
    return dict(head=head, vals=vals)


def listing():
    """{page: {name: values}}: the forward presets as the module page keeps them, the finder and façade ones of the store
    (WB1.0 and WB2.0 seeded on the first call)."""
    from waterbomb.symmetric import module_page as mp
    fwd = mp.presets()
    store, changed = _load(), False
    for page in ("finder", "facade"):
        have = store.setdefault(page, {})
        for n in SEEDS:
            if n not in have and n in fwd:
                have[n] = _seed(page, mp.inputs(fwd[n])); changed = True
    if changed:
        STORE.parent.mkdir(parents=True, exist_ok=True)
        STORE.write_text(json.dumps(store, indent=1) + "\n")
    order = lambda d: {k: d[k] for k in [*[s for s in SEEDS if s in d], *sorted(k for k in d if k not in SEEDS)]}     # noqa: E731
    return dict(sym=order(fwd), finder=order(store["finder"]), facade=order(store["facade"]))


def save(page, name, values):
    """Save the values of a page under a name (replaced when it exists); returns the name."""
    if page not in PAGES:
        raise ValueError(f"page is one of {PAGES}, not {page!r}")
    name = _safe(name)
    if page == "sym":
        from waterbomb.symmetric import module_page as mp
        return Path(mp.save_preset(name, values)).stem
    store = _load()
    store.setdefault(page, {})[name] = values
    STORE.parent.mkdir(parents=True, exist_ok=True)
    STORE.write_text(json.dumps(store, indent=1) + "\n")
    return name
