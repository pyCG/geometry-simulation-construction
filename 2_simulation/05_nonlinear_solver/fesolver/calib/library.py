"""The material library of the app: the calibrated input sets of every finished job of every project, newest first, for the
Simulation's material dropdown and for the button that sends a set to it. The tabs never call each other, the jobs write their
result.json and the library reads them."""
from __future__ import annotations

import json

from . import jobs as jb
from . import project as pj


def sets():
    """One entry per law and set of every calibration job, with the rovings of its specimen and its element size."""
    out = []
    for q in pj.projects():
        f = pj.ROOT / q["name"]; P = pj.load(f); B = P["specimens"]["bending"]
        for j in jb.listing(f):
            r = jb.root(f) / j["id"] / "result.json"
            if j["kind"] != "calibration" or j["state"] != "done" or not r.exists():
                continue
            R = json.loads(r.read_text(encoding="utf-8")); names = {s["key"]: s for s in R.get("sets", [])}
            for k, m in (R.get("materials") or {}).items():
                law, s_ = k.split("/")
                mis = (names.get("common" if s_ == "common" else law, {}).get("misfit") or {}).get(law) or {}
                label = "%s · %s · %s · %s" % (q["name"], j["id"], pj.LAW_NAMES[law], "own set" if s_ == "own" else "common set")
                if mis:
                    label += " (%s)" % ", ".join("%s %.1f %%" % (t, 100 * v) for t, v in mis.items())
                out.append(dict(id="%s/%s/%s" % (q["name"], j["id"], k), project=q["name"], job=j["id"], target=R.get("target", "coupons"), law=law, set=s_, label=label, E=m.get("E", P["concrete"]["E"]), nu=m.get("nu", P["concrete"]["nu"]),
                                f_t=m["f_t"], f_c=m.get("f_c", P["concrete"]["f_c"]), G_F=m["G_F"], E_r=m["E_r"], f_ru=m["f_ru"], A_warp=B["A_r"], A_weft=B["A_weft"], l_x=B["spacing"], l_e=R.get("l_e"), misfit=mis, finished=R.get("finished")))
    return out
