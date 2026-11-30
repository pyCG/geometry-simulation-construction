"""slab_cframe/nodes.py - the slab comparison of 12_MDO as cframe nodes (user, 2026-11-15: "create the slab_comparison app, using the cframe
interface").

The data come from scripts/slab_app.py, the functions the anywidget page of notebooks/slab_comparison.ipynb calls, and from slab_runs and
slab_compare; this package only draws them. One run is open at a time (slab_app keeps it module-wide and in runs/active.txt, shared with the
page of the notebook); a node that shows another run opens it first.

    RCSlabNode     1-1  the RC slab of the floor of a run: M-k, load against deflection, moments along the span
    DesignsNode    2-1  the waterbomb designs of a run: the cloud and its Pareto front against the RC slab, a design picked by a click
    RunsNode       3-1  the runs list: names, state, best design; rename, run again, stop, a new run of another span
    CompareNode    3-2  two or more runs compared (slab_compare): the four figures, the 3-D view and the table
"""
from __future__ import annotations

import base64
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "scripts"))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from cframe import CField, CNode  # noqa: E402

import slab_app as app  # noqa: E402
import slab_runs as runs  # noqa: E402

__all__ = ["RCSlabNode", "DesignsNode", "RunsNode", "CompareNode", "run_choices", "open_run", "front", "designs_figure", "mk_figure",
           "span_figure", "rc_figure"]

INK, PAPER, GRID = "#111111", "#ffffff", "#e3e3de"
RC, WB, FRONT, OUT, PICK = "#7f7f7f", "#00549f", "#111111", "#c9c9c4", "#d55e00"
DEFAULT_RUN = "size_L6000_tailored_guided"
AXES = {"w_qp": "deflection w_qp under g + g₂ + ψ₂ q_k [mm]", "gwp": "embodied carbon [kg CO₂-eq/m²]", "cost": "material cost [EUR/m²]",
        "M_R": "capacity M_R, own weight included [kN m/m]", "t_eq": "equivalent thickness t_eq [mm]", "kg": "heaviest module [kg]"}


# ── runs and the open run ──────────────────────────────────────────────────────────────────────────

def run_choices() -> list[tuple[str, str]]:
    """(name, id) of every run that is done and has designs, in the order of the runs list (newest first)."""
    return [(r["name"], r["id"]) for r in runs.listing() if r["state"] == "done" and r["openable"]]


def _default_name(choices=None) -> str:
    choices = choices if choices is not None else run_choices()
    return next((n for n, i in choices if i == DEFAULT_RUN), choices[0][0] if choices else "")


def _id_of(name: str) -> str | None:
    return next((i for n, i in run_choices() if n == name), None)


_INIT: dict = {}


def open_run(rid: str) -> dict:
    """The state of the page for the run rid (slab_app.init): opened when another run is open, kept until its archive changes."""
    stamp = os.path.getmtime(runs.family(rid))
    if app._active() != rid or _INIT.get(rid, (None,))[0] != stamp:
        _INIT[rid] = (stamp, app.open_run({"id": rid}))
    return _INIT[rid][1]


def _refresh_run_options(node: CNode, key_prefix: str) -> None:
    """The runs list changes while the app is open: the options of the field run are read again on every rerun."""
    choices = run_choices()
    names = [n for n, _ in choices]
    type(node)._cfields["run"].options = names or [""]
    node.pull_widget_state(key_prefix)
    if node.run not in names:
        node.set_field("run", _default_name(choices), key_prefix)


# ── figures (plotly, explicit ink: Streamlit's dark chart theme sets light text otherwise) ──────────────

def _layout(fig: go.Figure, title: str, x: str, y: str, height: int = 460, legend_bottom: bool = True) -> go.Figure:
    axis = dict(color=INK, gridcolor=GRID, zerolinecolor="#cfcfca", showline=True, linecolor=INK, mirror=True, tickfont=dict(color=INK),
                title_font=dict(color=INK))
    fig.update_layout(title=dict(text=title, x=0.01, xanchor="left", font=dict(color=INK, size=14)), paper_bgcolor=PAPER, plot_bgcolor=PAPER,
                      font=dict(color=INK), height=height, margin=dict(l=64, r=16, t=56, b=96 if legend_bottom else 48),
                      xaxis=dict(title=x, **axis), yaxis=dict(title=y, **axis),
                      legend=dict(orientation="h", yref="container", y=0.005, yanchor="bottom", x=0.01, font=dict(color=INK, size=11)))
    return fig


def front(x: np.ndarray, y: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Indices of the admissible points that no other admissible point beats in both x and y (both minimised), sorted by x."""
    idx = np.flatnonzero(ok)
    idx = idx[np.lexsort((y[idx], x[idx]))]
    out, best = [], np.inf
    for i in idx:
        if y[i] < best - 1e-12:
            out.append(i)
            best = y[i]
    return np.asarray(out, int)


def designs_figure(init: dict, x: str = "w_qp", y: str = "gwp", admissible_only: bool = False, pick: int | None = None) -> go.Figure:
    """Every stored design of the open run, the admissible ones (M_R in the band and carrying g + q) in colour, their Pareto front, the RC slab."""
    p = init["points"]
    X, Y = np.asarray(p[x], float), np.asarray(p[y], float)
    ok = np.asarray(p["M_ok"], bool) & np.asarray(p["serv_ok"], bool)
    hover = [f"design {i}<br>{p['n_x'][i]} x {p['n_y'][i]} units, L_z {p['L_z'][i]:g}, h {p['h'][i]:g}, e_x {p['e_x'][i]:g}, n_E {p['n_E'][i]}"
             f"<br>{p['gwp'][i]:.1f} kg CO₂-eq/m², {p['cost'][i]:.0f} EUR/m², w_qp {p['w_qp'][i]:.0f} mm" for i in range(len(X))]
    fig = go.Figure()
    if not admissible_only:
        bad = np.flatnonzero(~ok)
        fig.add_trace(go.Scattergl(x=X[bad], y=Y[bad], mode="markers", name="not admissible", marker=dict(color=OUT, size=5),
                                   customdata=bad, hovertext=[hover[i] for i in bad], hoverinfo="text"))
    good = np.flatnonzero(ok)
    fig.add_trace(go.Scattergl(x=X[good], y=Y[good], mode="markers", name="admissible: m_Ed ≤ M_R ≤ (1 + η) m_Ed, carries g + q",
                               marker=dict(color=WB, size=6, opacity=0.75), customdata=good, hovertext=[hover[i] for i in good], hoverinfo="text"))
    f = front(X, Y, ok)
    if len(f):
        fig.add_trace(go.Scatter(x=X[f], y=Y[f], mode="lines+markers", name="Pareto front", line=dict(color=FRONT, width=1.4),
                                 marker=dict(color=FRONT, size=5), customdata=f, hovertext=[hover[i] for i in f], hoverinfo="text"))
    rc = init["rc_point"]
    rx = {"w_qp": rc["w"], "gwp": rc["gwp"], "cost": rc["cost"], "M_R": rc["M_R"], "t_eq": rc["t_eq"]}
    if x in rx and y in rx:
        fig.add_trace(go.Scatter(x=[rx[x]], y=[rx[y]], mode="markers", name="RC slab", marker=dict(color=RC, size=13, symbol="square"),
                                 hoverinfo="text", hovertext=f"RC slab: {rc['gwp']:.1f} kg CO₂-eq/m², {rc['cost']:.0f} EUR/m², w {rc['w']:.1f} mm"))
    if pick is not None and 0 <= pick < len(X):
        fig.add_trace(go.Scatter(x=[X[pick]], y=[Y[pick]], mode="markers", name=f"selected, design {pick}", hoverinfo="skip",
                                 marker=dict(color="rgba(0,0,0,0)", size=17, line=dict(color=PICK, width=2.5))))
    if x == "w_qp":
        lim = float(np.asarray(p["L_y"], float)[0]) / 250.0
        fig.add_vline(x=lim, line=dict(color=INK, width=1, dash="dot"), annotation_text=f"L/250 = {lim:.0f} mm",
                      annotation_font_color=INK, annotation_position="top right")
        fig.update_xaxes(type="log")
    return _layout(fig, f"Waterbomb designs, {len(good)} of {len(X)} admissible", AXES.get(x, x), AXES.get(y, y), height=560)


def mk_figure(info: dict, rc: dict) -> go.Figure:
    """M-k per metre of width of the selected module at mid-span and of the RC slab, with their design moments."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rc["mk"]["k"], y=rc["mk"]["m"], mode="lines", name="RC slab", line=dict(color=RC, width=2)))
    fig.add_trace(go.Scatter(x=info["mk"]["k"], y=info["mk"]["m"], mode="lines", name="waterbomb, module at mid-span", line=dict(color=WB, width=2)))
    fig.add_hline(y=info["M_req"], line=dict(color=WB, width=1, dash="dot"), annotation_text=f"m_Ed {info['M_req']:.1f}", annotation_font_color=INK)
    if info.get("first"):
        k, m, what = info["first"]
        fig.add_trace(go.Scatter(x=[k], y=[m], mode="markers", name=what, marker=dict(color=PICK, size=9, symbol="x")))
    return _layout(fig, "M-k per metre of width", "curvature κ [1/m]", "M [kN m/m]", height=380)


def span_figure(span: dict) -> go.Figure:
    """m_Ed along the span (1.5 q) against M_R of each module (own weight taken off) and of the RC slab; moments hang on the tension side."""
    wb = span["wb"]
    L = wb["L"] if wb else span["rc"]["L"]
    y = np.linspace(0.0, L, 121)
    fig = go.Figure()
    me = span["rc"]["m_Ed"] if not wb else wb["m_Ed"]
    fig.add_trace(go.Scatter(x=y, y=-me * 4.0 * (y / L) * (1.0 - y / L), mode="lines", name="m_Ed = 1.5 q L²/8 along the span",
                             line=dict(color=INK, width=1.6)))
    fig.add_trace(go.Scatter(x=[0, L], y=[-span["rc"]["M_R"]] * 2, mode="lines", name=f"RC slab M_R {span['rc']['M_R']:.1f}",
                             line=dict(color=RC, width=2, dash="dash")))
    if wb:
        xs, ys = [], []
        for m in wb["mods"]:
            xs += [m["y0"], m["y1"], None]
            ys += [-m["M_R"], -m["M_R"], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="waterbomb M_R of each module", line=dict(color=WB, width=3)))
    return _layout(fig, "Moments along the span (tension side down)", "y [m]", "M [kN m/m]", height=380)


def rc_figure(rc: dict, view: str) -> go.Figure:
    """The RC slab alone: its M-k with m_Ed, or the imposed load against the mid-span deflection."""
    fig = go.Figure()
    if view == "load against deflection":
        fig.add_trace(go.Scatter(x=rc["ld"]["w"], y=rc["ld"]["q"], mode="lines", name="RC slab", line=dict(color=RC, width=2)))
        fig.add_hline(y=rc["q"], line=dict(color=INK, width=1, dash="dot"), annotation_text=f"q = {rc['q']:g} kN/m²", annotation_font_color=INK)
        return _layout(fig, f"RC slab {rc['title']}: imposed load against deflection", "mid-span deflection w [mm]", "imposed load q [kN/m²]")
    fig.add_trace(go.Scatter(x=rc["mk"]["k"], y=rc["mk"]["m"], mode="lines", name="RC slab", line=dict(color=RC, width=2)))
    fig.add_hline(y=rc["m_Ed"], line=dict(color=INK, width=1, dash="dot"), annotation_text=f"m_Ed {rc['m_Ed']:.1f}", annotation_font_color=INK)
    return _layout(fig, f"RC slab {rc['title']}: M-k per metre of width", "curvature κ [1/m]", "M [kN m/m]")


def _html(st, html: str) -> None:
    """The HTML tables of slab_report, with a little style, since the page's own CSS is not here."""
    st.html("<style>table{border-collapse:collapse;font-size:13px}td,th{border-bottom:1px solid #e3e3de;padding:2px 6px;text-align:left}"
            "</style>" + html)


# ── 1-1 the RC slab ─────────────────────────────────────────────────────────────────────────────────

class RCSlabNode(CNode):
    """The RC slab of the floor of a run, designed to EN 1992-1-1 (slab_rc_ec2), and the design moment of the floor."""

    name = "RC slab"
    run = CField(DEFAULT_RUN, label="Run (its floor)", kind="select", options=[""], help="The RC slab is designed for the floor and the load of this run.")
    view = CField("M-k", label="View", kind="select", options=["M-k", "load against deflection", "moments along the span"])

    def sync_state(self, key_prefix: str) -> None:
        _refresh_run_options(self, key_prefix)

    def render_model_view(self, key_prefix: str = "") -> None:
        import streamlit as st
        rid = _id_of(self.run) or DEFAULT_RUN
        open_run(rid)
        rc = app.rc_case({})
        st.markdown(f"**RC slab** {rc['title']} &nbsp;·&nbsp; m_Ed = {rc['m_Ed']:.1f} kN m/m, M_R = {rc['M_R']:.1f} kN m/m, w = {rc['w']:.1f} mm")
        fig = span_figure(app.span_of({})) if self.view == "moments along the span" else rc_figure(rc, self.view)
        st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_rc_plot")
        _html(st, rc["html"])


# ── 2-1 the waterbomb designs ───────────────────────────────────────────────────────────────────────

class DesignsNode(CNode):
    """The designs a run stored: every evaluated waterbomb, the admissible ones, their Pareto front and the RC slab. A click picks a design."""

    name = "Waterbomb designs"
    run = CField(DEFAULT_RUN, label="Run", kind="select", options=[""])
    x = CField("w_qp", label="x axis", kind="select", options=["w_qp", "cost", "M_R", "t_eq", "kg"])
    y = CField("gwp", label="y axis", kind="select", options=["gwp", "cost"])
    admissible_only = CField(False, label="Admissible designs only", kind="toggle")

    def sync_state(self, key_prefix: str) -> None:
        _refresh_run_options(self, key_prefix)

    def render_model_view(self, key_prefix: str = "") -> None:
        import streamlit as st
        rid = _id_of(self.run) or DEFAULT_RUN
        init = open_run(rid)
        best = init["best"]["decision"]
        skey = f"{key_prefix}_pick_{rid}"
        pick = st.session_state.get(skey, best)
        n = len(init["points"]["gwp"])
        if pick is None or not 0 <= pick < n:
            pick = best
        ev = st.plotly_chart(designs_figure(init, self.x, self.y, bool(self.admissible_only), pick), width="stretch",
                             key=f"{key_prefix}_cloud_{rid}", on_select="rerun", selection_mode="points")
        sel = (ev or {}).get("selection", {}).get("points", []) if isinstance(ev, dict) else getattr(getattr(ev, "selection", None), "points", [])
        if sel and sel[0].get("customdata") is not None:
            new = int(np.ravel(sel[0]["customdata"])[0])
            if new != pick:
                st.session_state[skey] = new
                st.rerun()
        if pick is None:
            st.info("No design of this run carries the load.")
            return
        c1, c2 = st.columns([1, 1])
        c1.markdown(f"**Design {pick}**{' — the least carbon of the run' if pick == best else ''}  \nclick a point to pick another")
        if c2.button("back to the least-carbon design", key=f"{key_prefix}_best", disabled=pick == best):
            st.session_state[skey] = best
            st.rerun()
        d = app.design({"i": int(pick)})
        info, rc = d["info"], app.rc_case({})
        st.caption(info["title"])
        a, b = st.columns(2)
        a.plotly_chart(mk_figure(info, rc), width="stretch", key=f"{key_prefix}_mk")
        b.plotly_chart(span_figure(app.span_of({"i": int(pick)})), width="stretch", key=f"{key_prefix}_span")
        t1, t2, t3 = st.tabs(["against the RC slab", "rules", "module"])
        with t1:
            _html(st, info["vs"])
        with t2:
            _html(st, info["rules"])
        with t3:
            _html(st, info["module"])


# ── 3-1 the runs ───────────────────────────────────────────────────────────────────────────────────

class RunsNode(CNode):
    """The runs list of the slab page (slab_runs): every search with its inputs, to rename, run again, stop, or start for another span."""

    name = "Runs"
    span = CField(6.0, label="Span of a new run L_x = L_y", unit="m", kind="number", min=2.0, max=12.0, step=0.5,
                  help="A new run with the inputs of the run selected in the list and this floor; it waits in the queue.")
    method = CField("guided", label="Method of a new run", kind="select", options=["guided", "nsga"],
                    help="guided: about 15 min; nsga: NSGA-II over all variables, about an hour.")

    def render_model_view(self, key_prefix: str = "") -> None:
        import streamlit as st
        rr = runs.listing()
        rows = [dict(name=r["name"], method=r["method"], state=r["state"] + (f" {100 * r['n'] / r['N']:.0f} %" if r["state"] == "running" and r["N"] else ""),
                     time=r["time"], started=r["created"], best=round(r["best"]["gwp"], 2) if r.get("best") else None,
                     design=(r["best"] or {}).get("text", ""), inputs=", ".join(r["changes"]) or "defaults") for r in rr]
        st.dataframe(rows, hide_index=True, width="stretch", height=min(420, 36 + 35 * len(rows)),
                     column_config={"best": st.column_config.NumberColumn("kg CO₂-eq/m²", format="%.2f")})
        names = [r["name"] for r in rr]
        if not names:
            return
        name = st.selectbox("Run", names, key=f"{key_prefix}_sel")
        r = rr[names.index(name)]
        with st.form(f"{key_prefix}_rename", border=False):
            c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
            new = c1.text_input("Name", value=r["name"], help="Empty gives back the name made from the inputs.")
            if c2.form_submit_button("Rename"):
                runs.rename(r["id"], new)
                st.rerun()
        c = st.columns(3)
        if c[0].button("run again" if r["state"] != "saved" else "run", key=f"{key_prefix}_again", disabled=r["stored"] or r["state"] in ("running", "queued")):
            runs.queue(r["id"])
            st.rerun()
        if c[1].button("stop", key=f"{key_prefix}_stop", disabled=r["state"] not in ("running", "queued")):
            runs.stop(r["id"])
            st.rerun()
        if c[2].button(f"▶ new run, {float(self.span):g} m, {self.method}", key=f"{key_prefix}_new", disabled=r["stored"]):
            values = dict(runs.get(r["id"])["values"], L_x=1000.0 * float(self.span), L_y=1000.0 * float(self.span))
            runs.create(values, self.method, "queued")
            st.rerun()
        if any(x["state"] in ("running", "queued") for x in rr):
            st.caption("A run is going: the list is read again every 5 s.")
            time.sleep(5)
            st.rerun()


# ── 3-2 the comparison of runs ─────────────────────────────────────────────────────────────────────

_CMP: dict = {}


class CompareNode(CNode):
    """Two or more runs compared (slab_compare.build): the Pareto fronts, carbon, cost, mass, utilisation and capacity against the RC slab,
    the use of the material along the span, the whole floor, a 3-D view and the table. Run A is the reference of the changes."""

    name = "Compare runs"

    def render_model_view(self, key_prefix: str = "") -> None:
        import streamlit as st
        import slab_compare
        choices = run_choices()
        names = [n for n, _ in choices]
        ids = dict(choices)
        by_id = {i: n for n, i in choices}
        default = [by_id[i] for i in slab_compare.DEFAULT if i in by_id]
        picked = st.multiselect("Runs, in the order of comparison (A is the reference)", names, default=default, key=f"{key_prefix}_runs")
        go_ = st.button("compare", key=f"{key_prefix}_go", type="primary", disabled=len(picked) < 2)
        rid = [ids[n] for n in picked]
        key = (tuple(rid), tuple(os.path.getmtime(runs.family(r)) for r in rid), tuple(picked))
        if go_ and key not in _CMP:
            with st.spinner(f"building the comparison of {len(rid)} runs (a run read for the first time takes a few seconds)"):
                _CMP[key] = slab_compare.build(rid)
        res = _CMP.get(key)
        if res is None:
            st.caption("pick two or more runs, then compare")
            return
        st.markdown(f"**{res['head']}**  \n" + "  \n".join(
            f"<span style='display:inline-block;width:11px;height:11px;background:{c};margin-right:6px'></span>{n}" for n, c in zip(res["names"], res["cols"])),
            unsafe_allow_html=True)
        for f in res["figs"]:
            st.subheader(f["title"])
            st.markdown(f"<span style='font-size:13px'>{f['note']}</span>", unsafe_allow_html=True)
            st.image(base64.b64decode(f["png"]), width="stretch")
        st.subheader("5  Load capacity, embodied carbon and material cost in 3-D")
        st.markdown(f"<span style='font-size:13px'>{res['plot3d_note']}</span>", unsafe_allow_html=True)
        st.iframe(res["plot3d"], height=680)            # plotly HTML that slab_compare writes, not user input
        st.subheader("6  Table")
        _html(st, res["table"])
