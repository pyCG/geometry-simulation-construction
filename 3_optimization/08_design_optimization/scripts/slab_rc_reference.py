"""slab_rc_reference - the constants of the RC slab, its steel quantity, kg CO2-eq and EUR per m2. Units N and mm unless a name says otherwise."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "09_life_cycle_assessment", "scripts"))            # slab_lca, stage 09
import slab_inputs  # noqa: E402
import slab_lca  # noqa: E402

slab_lca.apply_inputs(slab_inputs.load())
OUTPUT_DIR = os.path.join(HERE, "..", "output", "Slab_Comparison")
L = float(slab_inputs.DEFAULTS["L_y"])
GAMMA_RC = 25.0e-6             # weight density of reinforced concrete
RHO_S = 7850e-9
E_S = 200000.0
ANCHOR = 100.0                 # bar end past the support line
EDGE_TOP_SHARE, EDGE_TOP_LENGTH = 0.25, 0.2   # top bars at the two supported edges, share of A_s and of the span
TRANSVERSE = 0.2               # bars across the span, share of A_s
EXTRAS = 1.05                  # chairs and tie wire, assumed


def steel_per_m2(a_s):
    """Steel per m2 of floor from the layout: main bars, bars across, top bars at the supports [kg/m2]. a_s per mm of width."""
    bar = L + 2.0 * ANCHOR
    edges = 2.0 * EDGE_TOP_SHARE * a_s * L * (EDGE_TOP_LENGTH * L + ANCHOR)
    return ((1.0 + TRANSVERSE) * a_s * L * bar + edges) * RHO_S * EXTRAS / (L * L) * 1e6


def with_lca(c):
    return dict(c, lca={k: slab_lca.rc_per_m2(c["h"], c["steel_kg_m2"], k) for k in slab_lca.LEVELS})
