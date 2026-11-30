"""The experiments of the Experiment tab: the test data of modules, assemblies and specimens, per category, in the store the solver
already keeps (10_Modeling/simulations/curve_groups.json, fesolver.curves): the built-in tests of a category (fesolver.curves.references:
WB1.0 module FOLD-S-24, WB1.0 assembly WB_1 and WB_2, the coupons) and the curves added here (kind experiment, with the object
module | assembly | specimen). Force F in N in the store, deflection w in mm. The results page shows them with the runs of their category.

A file is read as a table (CSV, TXT, DAT: separator and decimal comma found; XLSX: the first sheet), its numeric columns offered, the
force and the deflection guessed by name and unit.
"""
from __future__ import annotations

import base64
import io
import re
import time

import numpy as np

from .paths import MODELING, add_thesis_packages

SIM = MODELING / "simulations"
OBJECTS = ("module", "assembly", "specimen")
DEFAULT_OBJECT = dict(wb10_module="module", wb20_module="module", wb10_assembly="assembly", coupon_tension="specimen", coupon_bending="specimen")


def _curves():
    add_thesis_packages()
    from fesolver import curves
    return curves


def _fmax(F):
    F = np.asarray(F, float)
    return float(np.nanmax(F)) if len(F) else None


def listing() -> dict:
    """Every category with its experiments: built-in tests and the added ones (id, label, object, points, F_max [kN], w at F_max)."""
    cv = _curves(); c = cv.load_config(SIM); objects = {**DEFAULT_OBJECT, **c.get("objects", {})}
    out = []
    for g in c["groups"]:
        gid = g["id"]; ex = []
        try:
            refs = cv.references(gid) if gid in cv.GROUPS else []
        except Exception:
            refs = []
        for x in refs:
            if x.get("source") == "test" and x.get("F") and x["id"] not in c["hidden"]:
                F = np.asarray(x["F"], float); k = int(np.nanargmax(F))
                ex.append(dict(id=x["id"], label=c["labels"].get(x["id"], x["label"]), builtin=True, object=objects.get(gid, ""), n=len(F),
                               F_max=round(float(F[k]) / 1e3, 3), w_max=round(float(x["w"][k]), 2)))
        for x in c["curves"]:
            if x["group"] == gid and x["kind"] == "experiment":
                F = np.asarray(x["F"], float); k = int(np.nanargmax(F))
                ex.append(dict(id=x["id"], label=c["labels"].get(x["id"], x["label"]), builtin=False, object=x.get("object", objects.get(gid, "")), n=len(F),
                               F_max=round(float(F[k]) / 1e3, 3), w_max=round(float(x["w"][k]), 2), file=x.get("file", ""), added=x.get("added", "")))
        out.append(dict(id=gid, title=g["title"], object=objects.get(gid, ""), experiments=ex))
    return dict(categories=out, objects=list(OBJECTS))


def curve(cid: str) -> dict:
    """One experiment: w [mm], F [kN]."""
    cv = _curves(); c = cv.load_config(SIM)
    for x in c["curves"]:
        if x["id"] == cid:
            return dict(id=cid, label=c["labels"].get(cid, x["label"]), w=x["w"], F=(np.asarray(x["F"], float) / 1e3).tolist())
    g = cid.split(":")[1] if cid.count(":") >= 2 else ""
    for x in cv.references(g) if g in cv.GROUPS else []:
        if x["id"] == cid:
            return dict(id=cid, label=c["labels"].get(cid, x["label"]), w=list(map(float, x["w"])), F=(np.asarray(x["F"], float) / 1e3).tolist())
    raise KeyError(cid)


def parse(name: str, b64: str) -> dict:
    """The numeric columns of a file of test data, the deflection and the force guessed (by name, then by range)."""
    import pandas as pd
    raw = base64.b64decode(b64)
    if name.lower().endswith((".xlsx", ".xlsm")):
        df = pd.read_excel(io.BytesIO(raw))
    else:
        text = raw.decode("utf-8", errors="replace")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        sample = "\n".join(lines[:200])
        sep = "\t" if "\t" in sample else ";" if sample.count(";") > sample.count(",") / 3 else ","
        dec = "," if sep != "," and re.search(r"\d,\d", sample) else "."          # a decimal comma only beside another separator
        if not any(c in sample for c in "\t;,"):
            sep = r"\s+"
        df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, decimal=dec, engine="python")
        if not any(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns):           # a header line of units under the names
            df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, decimal=dec, engine="python", skiprows=[1])
    cols = {}
    for c in df.columns:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().sum() >= 2:
            cols[str(c)] = v.tolist()
    if not cols:
        raise ValueError("no numeric column in the file")
    names = list(cols)
    guess = lambda pat: next((n for n in names if re.search(pat, n, re.I)), None)   # noqa: E731
    w = guess(r"^w\b|weg|deflect|durchb|displac|verschieb|stroke|travel|mm") or names[0]
    F = guess(r"^f\b|kraft|force|load|last|kn\b|\bn\]") or (names[1] if len(names) > 1 else names[0])
    if F == w and len(names) > 1:
        F = next(n for n in names if n != w)
    unit = "kN" if re.search(r"kn", F, re.I) or np.nanmax(np.abs(cols[F])) < 200 else "N"
    return dict(columns=names, data={n: [None if v != v else float(v) for v in cols[n]] for n in names}, rows=len(df), w=w, F=F, F_unit=unit)


def add(body: dict) -> dict:
    """An experiment into its category (a new category with its object made first): w [mm], F [kN] as given -> N in the store."""
    cv = _curves()
    g = body.get("group") or ""
    if body.get("new_group"):
        before = {x["id"] for x in cv.load_config(SIM)["groups"]}
        cv.edit(SIM, "add", title=str(body["new_group"]).strip())
        g = next(x["id"] for x in cv.load_config(SIM)["groups"] if x["id"] not in before)
    obj = body.get("object") if body.get("object") in OBJECTS else ""
    if obj:                                                            # the object of the category, kept beside its groups
        c = cv.load_config(SIM); c.setdefault("objects", {}).setdefault(g, obj); cv.save_config(SIM, c)
    w = [float(v) for v in body["w"]]; F = [1e3 * float(v) for v in body["F"]]
    cv.edit(SIM, "import", group=g, kind="experiment", label=str(body.get("label") or body.get("file") or "experiment"), w=w, F=F,
            file=str(body.get("file") or ""), object=obj, note=str(body.get("note") or ""), added=time.strftime("%Y-%m-%d %H:%M"))
    return listing()


def remove(cid: str) -> dict:
    cv = _curves()
    cv.edit(SIM, "remove" if cid.startswith("imp:") else "hide", id=cid)
    return listing()


def rename(cid: str, label: str) -> dict:
    _curves().edit(SIM, "label", id=cid, label=label)
    return listing()
