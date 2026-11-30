"""
Panel of notebooks/formwork.ipynb: ipywidgets over the page of the formwork (kernel needed).

    p = panel("WB2.0")          # the panel in the notebook; p.controls holds the widgets by name

The module: a preset of the module page (1_geometry/01_differentiable_geometry/presets/<name>.json, WB2.0, WB1.0 and every module
saved there) gives the start values, and the sliders set the module (a, b, c, gamma, e_x, e_y, h) and its bolts
(d_b, and e_b, d_1, d_2 when the bolt layout per bolt of the preset is not used), each within the range over which
the module is valid with the others held (constraints.valid_ranges), and the stage cast (TMSEB, TMSE, TMS).  'save
module' writes the module of the sliders as a new preset, which the module page lists as well.  The formwork: the
tolerance dz of the upper formwork per facet, the width w_f of the side parts, the thickness h_formwork of the
moulds, the thickness t_flange of the flanges, the largest spacing s_b of the bolts and the thickness t_slit of the
slit parts.  The sectioning: the build volume of the printer (bed x, y, z) and the cuts of the moulds besides
x = 0 and y = 0, automatic (as few as make every segment fit the bed, c_cut off the slit parts and the placeholders)
or given (x and y of the quarter, comma separated; 182.75 along y for WB2.0 as formwork_v3.3dm, only while the
module is the preset: a module slider moved makes them automatic; cuts given that leave a segment off the bed are
replaced by automatic ones along that axis).  Every change rebuilds the
module and the formwork (a few seconds) and redraws the page, which keeps its camera, toggles, explode and section.
The panel writes one line only for a module or formwork that cannot be built (the last view stays, greyed), a
segment that does not fit the bed, and the results of 'check', 'write STL' and 'save module'.  'check' runs the
demoulding, overlap and closure checks of the formwork shown, 'write STL' writes its parts and the page to
outputs/formwork/.
"""
from __future__ import annotations

import html
import json
import uuid

import numpy as np

import formwork as fw
import formwork_page as fp
import formwork_steps as steps

#: name, label, min, max, step of the sliders (gamma in degrees)
MODULE = [("a", "a [mm]", 50.0, 600.0, 0.5), ("b", "b [mm]", 100.0, 700.0, 0.5), ("c", "c [mm]", 20.0, 400.0, 0.5),
          ("gamma", "γ [°]", 10.0, 80.0, 0.1), ("e_x", "e_x [mm]", 0.0, 150.0, 0.5), ("e_y", "e_y [mm]", 0.0, 150.0, 0.5),
          ("h", "h [mm]", 5.0, 40.0, 0.5)]
BOLTS = [("d_b", "d_b [mm]", 4.0, 30.0, 0.5), ("e_b", "e_b [mm]", 5.0, 120.0, 0.5),
         ("d1", "d_1 [mm]", -80.0, 150.0, 0.5), ("d2", "d_2 [mm]", -80.0, 150.0, 0.5)]
FORMWORK = [("w_f", "w_f side parts [mm]", 5.0, 60.0, 0.5), ("h_formwork", "h_formwork [mm]", 5.0, 30.0, 0.5),
            ("t_flange", "t_flange [mm]", 10.0, 40.0, 0.5), ("s_b", "s_b bolt spacing [mm]", 40.0, 250.0, 5.0),
            ("t_slit", "t_slit slit part [mm]", 5.0, 20.0, 0.1)]
#: the sectioning: build volume of the printer and the clearance of an automatic cut
SECTION = [("bed_x", "bed x [mm]", 100.0, 1000.0, 5.0), ("bed_y", "bed y [mm]", 100.0, 1000.0, 5.0),
           ("bed_z", "bed z [mm]", 100.0, 1000.0, 5.0), ("c_cut", "c_cut clearance [mm]", 0.0, 40.0, 0.5)]
#: cuts of the preset, as formwork_v3.3dm for WB 2.0; every other module starts with automatic cuts
PRESET_CUTS = {"WB2.0": ("", "182.75")}
STAGES = ("TMSEB", "TMSE", "TMS")
DZ_MAX = 8.0


def panel(start=steps.MODULE, height=640, show=True):
    """The panel (see the module docstring); returns it, panel.controls holds the widgets by name."""
    import ipywidgets as widgets
    from IPython.display import display

    from waterbomb.symmetric import module_page
    from waterbomb.symmetric.constraints import valid_ranges

    names = list(steps.presets())
    key = "wb-formwork-" + uuid.uuid4().hex[:8]
    W = dict(layout=widgets.Layout(width="320px"), style={"description_width": "140px"})
    sl = dict(continuous_update=False, readout_format=".1f", **W)
    C = {"module": widgets.Dropdown(options=names, value=start if start in names else names[0], description="module",
                                    **W),
         "stage": widgets.Dropdown(options=STAGES, value="TMSEB", description="stage cast", **W),
         "layout": widgets.Checkbox(description="bolt layout of the module (per bolt)", indent=False,
                                    layout=widgets.Layout(width="320px"))}
    for name, label, lo, hi, step in MODULE + BOLTS + FORMWORK + SECTION:
        C[name] = widgets.FloatSlider(min=lo, max=hi, step=step, description=label, **sl)
    C["cuts"] = widgets.Dropdown(options=["automatic", "given"], value="automatic", description="cuts", **W)
    C["cuts_x"] = widgets.Text(description="cuts x [mm]", placeholder="e.g. 140, 260 (empty: automatic)",
                               continuous_update=False, **W)
    C["cuts_y"] = widgets.Text(description="cuts y [mm]", placeholder="e.g. 182.75 (empty: automatic)",
                               continuous_update=False, **W)
    for f in fw.FACETS:
        C["dz_" + f] = widgets.FloatSlider(min=0.0, max=DZ_MAX, step=0.5, description=f"dz {f} [mm]", **sl)
    reset = widgets.Button(description="reset to the module", layout=widgets.Layout(width="320px"))
    new_name = widgets.Text(placeholder="name of the new module", layout=widgets.Layout(width="200px"))
    save = widgets.Button(description="save module", layout=widgets.Layout(width="115px"),
                          tooltip="save the module of the sliders as 1_geometry/01_differentiable_geometry/presets/<name>.json")
    check = widgets.Button(description="check", layout=widgets.Layout(width="155px"))
    write = widgets.Button(description="write STL", layout=widgets.Layout(width="155px"))
    view = widgets.HTML(layout=widgets.Layout(width="100%"))
    note = widgets.HTML()
    state = {"busy": False, "sig": None, "wb": None, "ranges": {}, "F": None, "cache": {}, "preset": {}}
    module_keys = [n for n, *_ in MODULE + BOLTS]

    def frame(page, stale=False):
        return (f'<iframe srcdoc="{html.escape(page, quote=True)}" style="width:100%;height:{height}px;'
                f'border:1px solid #ddd;opacity:{0.3 if stale else 1}"></iframe>')

    def say(lines, error=False):
        colour = "#b00" if error else "#222"
        note.value = (f"<span style='color:{colour}'>" + html.escape(" ".join(lines)) + "</span>") if lines else ""

    def set_values(values):
        state["busy"] = True
        try:
            for k, v in values.items():
                w = C[k]
                if isinstance(w, widgets.FloatSlider):
                    w.max, w.min = max(w.max, v), min(w.min, v)
                w.value = v
            for k in ("cuts_x", "cuts_y"):
                C[k].disabled = C["cuts"].value != "given"
        finally:
            state["busy"] = False

    def set_range(name, lo, hi):
        """Slider range [lo, hi] rounded inward to its step, the current value kept."""
        w = C[name]
        lo = np.ceil(lo / w.step - 1e-9) * w.step
        hi = np.floor(hi / w.step + 1e-9) * w.step
        lo, hi = float(min(lo, w.value)), float(max(hi, w.value, lo))
        if lo > w.max:
            w.max, w.min = hi, lo
        else:
            w.min, w.max = lo, hi

    def load_preset(*_):
        p = module_page.inputs(steps.presets()[C["module"].value])
        state["preset"] = p
        values = {k: (float(np.degrees(p[k])) if k == "gamma" else float(p[k])) for k in module_keys}
        values.update(stage=p["stage"] if p["stage"] in STAGES else "TMSEB", layout=bool(p.get("bolt_config")))
        D = fw.FormworkDesign()
        values.update({n: float(getattr(D, n)) for n, *_ in FORMWORK})
        values.update(bed_x=D.bed[0], bed_y=D.bed[1], bed_z=D.bed[2], c_cut=D.c_cut)
        cx, cy = PRESET_CUTS.get(C["module"].value, ("", ""))
        values.update(cuts="given" if (cx or cy) else "automatic", cuts_x=cx, cuts_y=cy)
        values.update({"dz_" + f: float(D.dz_map.get(f, 0.0)) for f in fw.FACETS})
        set_values(values)
        redraw()

    def preset_value(k):
        p = state["preset"]
        return float(np.degrees(p[k])) if k == "gamma" else float(p[k])

    def values():
        """The inputs of the module page for the sliders: the preset with the module, the bolts and the stage."""
        v = dict(state["preset"])
        v.update({k: C[k].value for k in module_keys})
        v["gamma"] = float(np.radians(v["gamma"]))
        v["stage"] = C["stage"].value
        v["bolt_config"] = state["preset"].get("bolt_config", "") if C["layout"].value else ""
        return v

    def module():
        """The module of the sliders (rebuilt when they changed) and the valid ranges of its inputs."""
        v = values()
        sig = tuple((k, v[k]) for k in module_keys + ["bolt_config"])
        if state["sig"] != sig:
            wb, _ = steps.module_of(v)
            cfg = json.loads(v["bolt_config"]) if v["bolt_config"] else None
            params = dict({k: v[k] for k in module_keys}, bolt_config=cfg, l_x=v["l_x"], l_y=v["l_y"],
                          c_reinf=v["c_reinf"], layers=[v["z_m"]])
            state["wb"], state["sig"] = wb, sig
            state["ranges"] = valid_ranges(params, [k for k in module_keys
                                                    if not (cfg and k in ("e_b", "d1", "d2"))], pocket=False)
        return state["wb"], sig

    def cuts(text):
        """The cuts typed (mm, comma separated), None for an empty field (automatic)."""
        vals = [float(t) for t in text.replace(";", ",").split(",") if t.strip()]
        return tuple(vals) if vals else None

    def design():
        dz = tuple((f, C["dz_" + f].value) for f in fw.FACETS if C["dz_" + f].value > 0)
        given = C["cuts"].value == "given"
        return fw.FormworkDesign(dz=dz, cast=C["stage"].value, bed=(C["bed_x"].value, C["bed_y"].value, C["bed_z"].value),
                                 c_cut=C["c_cut"].value, cuts_x=cuts(C["cuts_x"].value) if given else None,
                                 cuts_y=cuts(C["cuts_y"].value) if given else None,
                                 **{n: C[n].value for n, *_ in FORMWORK})

    def redraw(*_):
        if state["busy"]:
            return
        say(["building ..."])
        # the cuts of the preset belong to its module: once a slider of the module moves they become automatic
        cx, cy = PRESET_CUTS.get(C["module"].value, ("", ""))
        if (C["cuts"].value == "given" and (C["cuts_x"].value, C["cuts_y"].value) == (cx, cy) and (cx or cy)
                and any(abs(C[k].value - preset_value(k)) > 1e-9 for k in module_keys)):
            set_values({"cuts": "automatic"})
        for k in ("e_b", "d1", "d2"):
            C[k].disabled = C["layout"].value
        for k in ("cuts_x", "cuts_y"):
            C[k].disabled = C["cuts"].value != "given"
        try:
            wb, sig = module()
            state["busy"] = True
            try:
                for name, (lo, hi) in state["ranges"].items():
                    if name == "gamma":
                        lo, hi = np.degrees(lo), np.degrees(hi)
                    set_range(name, lo, hi)
            finally:
                state["busy"] = False
            D = design()
            ck = (sig, D)
            F = state["cache"].get(ck)
            if F is None:
                F = fw.build(wb, D)
                state["cache"][ck] = F
                while len(state["cache"]) > 6:
                    state["cache"].pop(next(iter(state["cache"])))
            state["F"] = F
            name = C["module"].value
            steps._LAST["F"], steps._LAST["name"] = F, name
            P = fw.part_table(F)
            off = [k for k in P.index if not P.loc[k, "fits"] and "_UR" in k]
            page = fp.page(F, title=f"Formwork {name}", key=key)
            state["page"] = page
            view.value = frame(page)
            say(["does not fit the bed: " + ", ".join(off)] if off else [], error=bool(off))
        except Exception as e:                             # a module or formwork that cannot be built: the last
            say([f"{type(e).__name__}: {e}"], error=True)   # view stays, greyed, it is not of the sliders
            if state.get("page"):
                view.value = frame(state["page"], stale=True)

    def run_save(*_):
        name = new_name.value.strip()
        if not name:
            say(["give the new module a name first"], error=True)
            return
        path = module_page.save_preset(name, values())
        state["busy"] = True
        try:
            C["module"].options = list(steps.presets())
            C["module"].value = path.stem
            state["preset"] = module_page.inputs(steps.presets()[path.stem])
        finally:
            state["busy"] = False
        new_name.value = ""
        say([f"saved {path.stem}"])

    def run_check(*_):
        F = state["F"]
        if F is None:
            return
        say(["checking ..."])
        dm = fw.demould_check(F)
        ov = [r for r in fw.overlap_check(F) if r["overlap [mm3]"] > 1.0]
        cl = fw.closure_check(F)
        bad = [k for k, d in F.parts.items() if d["mesh"].body_count > 1 or not d["mesh"].is_watertight]
        fails = ([] if all(r["free"] for r in dm) else ["demoulding blocked"]) + \
            [f"overlap {r['part']} / {r['against']}" for r in ov] + \
            ([f"leak {cl['leak [mm3]']} mm3"] if cl["leak regions"] else []) + [f"{k} not closed" for k in bad]
        say(["; ".join(fails) if fails else "check passed"], error=bool(fails))

    def run_write(*_):
        F = state["F"]
        if F is None:
            return
        say(["writing ..."])
        files = fw.export_stl(F, steps.OUT / "stl")
        fp.save(fp.page(F, title=f"Formwork {C['module'].value}"), steps.OUT / "formwork.html")
        say([f"{len(files)} STL files written"])

    C["module"].observe(load_preset, "value")
    reset.on_click(load_preset)
    save.on_click(run_save)
    check.on_click(run_check)
    write.on_click(run_write)
    for k, w in C.items():
        if k != "module":
            w.observe(redraw, "value")
    load_preset()
    box = lambda keys: widgets.VBox([C[k] for k in keys])
    head = lambda text: widgets.HTML(f"<b>{text}</b>")
    panel_ = widgets.VBox([
        widgets.HBox([widgets.VBox([C["module"], reset, widgets.HBox([new_name, save]), C["stage"],
                                    widgets.HBox([check, write])]),
                      box([n for n, *_ in MODULE[:4]]), box([n for n, *_ in MODULE[4:]])]),
        head("bolts"), widgets.HBox([box(["layout", "d_b"]), box(["e_b", "d1"]), box(["d2"])]),
        head("formwork"),
        widgets.HBox([box(["dz_I", "dz_II", "dz_III", "dz_IV"]), box(["dz_V", "dz_VI", "dz_VII"]),
                      box([n for n, *_ in FORMWORK])]),
        head("sectioning"),
        widgets.HBox([box(["bed_x", "bed_y", "bed_z"]), box(["cuts", "cuts_x", "cuts_y"]), box(["c_cut"])]),
        note, view])
    panel_.controls, panel_.view, panel_.note = C, view, note
    panel_.save_name, panel_.save_button = new_name, save
    if show:
        display(panel_)
    return panel_
