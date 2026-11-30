"""slab_cframe/app.py - Streamlit entry point of the slab comparison in the cframe AppFrame.

    bash 3_optimization/08_design_optimization/slab_cframe/run.sh            -> http://localhost:8524/slab/
"""
import os
import sys

import streamlit as st

st.set_page_config(page_title="Slab comparison", page_icon="🏗️", layout="wide", initial_sidebar_state="expanded")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                          # 08_design_optimization, so that slab_cframe imports as a package

from cframe import AppFrame  # noqa: E402

from slab_cframe.registry import PARTS  # noqa: E402

AppFrame(
    title="Slab comparison",
    icon="🏗️",
    subtitle="An RC slab against its bolted waterbomb equivalents: embodied carbon, material cost, capacity and deflection",
    parts=PARTS,
    default_layout="2col",
).activate()
