"""Minimal Streamlit front end for the waterbomb module.

Run:  streamlit run examples/streamlit_app.py
"""
import streamlit as st
import plotly.graph_objects as go

from waterbomb.symmetric.service import PARAM_SCHEMA, build, geometry

st.title("Waterbomb module")
params = {}
for name, (default, unit, doc) in PARAM_SCHEMA.items():
    hi = default * 3 if name != "gamma" else 1.4
    params[name] = st.sidebar.slider(f"{name} [{unit}] — {doc}",
                                     0.01, float(hi), float(default))
stage = st.sidebar.selectbox("stage", ["TM", "TMS", "TMSE", "TMSEB"], index=3)

wb = build(params)
mesh = geometry(wb, stage=stage)
tris = [(p[0], p[i], p[i + 1]) for p in mesh["polygons"]
        for i in range(1, len(p) - 1)]
x, y, z = zip(*mesh["vertices"])
i, j, k = zip(*tris)
st.plotly_chart(go.Figure(go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k,
                                    opacity=0.9)), use_container_width=True)
