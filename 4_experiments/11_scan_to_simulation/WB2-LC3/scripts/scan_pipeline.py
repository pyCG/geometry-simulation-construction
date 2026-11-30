"""Computation for the WB2-LC3 scan comparison -- NO plotting here.

`scan_plots.py` (same folder) holds every figure; the notebook
`scan_comparison.ipynb` contains only the mathematical explanation and
one-line calls into these two modules. Heavy computation is cached to
Output/cache/ (delete a module's .pkl to force a fresh run).

Raw-scan h_z arrays (M*_hz_raw_points/values.npy) are produced by
../raw_hz_check.py -- rerun it after any alignment change.
"""
import contextlib
import gc
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import trimesh

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# public repository: the waterbomb package of stage 01 (1_geometry/01_differentiable_geometry), first on the path
REPO = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "..", "1_geometry", "01_differentiable_geometry"))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from waterbomb import WaterbombModule
from waterbomb.symmetric.scan import (
    _poly_design,
    build_nominal_mesh, load_scan, remove_floor_plane, register_scan,
    register_scan_similarity,
    refine_registration_to_hub_plane, decimate_mesh,
    deviation_field, deviation_stats, hausdorff_distance,
    fit_parameters, PARAM_NAMES,
    assign_points_to_facets, fit_facet_planes, reconstruct_from_planes,
    facet_placement_deviation, orient_outward,
    poisson_reconstruct, compare_reconstructions,
    compute_thickness_field, compute_z_thickness_field,
    filter_panel_thickness, thickness_deviation_stats,
    facet_thickness_reference,
    facet_pair_decomposition,
    nominal_bolt_hole_centers, bolt_hole_deviation,
    cross_module_stats, export_fe_surfaces,
    _sign_combinations,
    clean_scan_mesh, closest_on_surface, mid_surface_deviation,
)

REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".."))
#: a scan campaign is a folder with the raw STLs in raw/ and the caches in cache/;
#: SCAN_DATA_DIR and SCAN_OUT_DIR point the pipeline at another campaign (the scan
#: app sets them, and isolated workers inherit them)
OUT = os.environ.get("SCAN_OUT_DIR") or os.path.join(BASE_DIR, "Output")
DATA_DIR = os.environ.get("SCAN_DATA_DIR") or os.path.join(os.path.dirname(BASE_DIR), "data", "WB2-LC3")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
os.makedirs(OUT, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

#: Every scan of the campaign, keyed by its scan id. A specimen id names the
#: physical module and is never reused: M1-M4 the LC3 series of the paper,
#: E01-E16 the WB2.0 series, EK01-EK06 the older Instron batch (E01-K ...
#: E06-K in the manufacturing plan). A scan id is <specimen>_<scan date>,
#: fixed at capture; the age at the scan (days after demoulding) is derived
#: from the dates and shown in the labels, d0 = scanned at demoulding.
#: M1-M4 keep their bare ids, the paper's names.
SCAN_REGISTRY = {
    **{m: dict(specimen=m, file=f"WB2-LC3-{m}.stl", group="M")
       for m in ("M1", "M2", "M3", "M4")},
    "E01_20260924": dict(specimen="E01", file="E01-ausschalen-20260924.stl", group="E",
                         date="2026-09-24", demoulded="2026-09-24"),
    "E01_20261002": dict(specimen="E01", file="E01-8Tage-20261002.stl", group="E",
                         date="2026-10-02", demoulded="2026-09-24"),
    "E02_20260924": dict(specimen="E02", file="E02-ausschalen-20260924.stl", group="E",
                         date="2026-09-24", demoulded="2026-09-24"),
    "E02_20261002": dict(specimen="E02", file="E02-8Tage-20261002.stl", group="E",
                         date="2026-10-02", demoulded="2026-09-24"),
    "E03_20260925": dict(specimen="E03", file="E03-ausschalen - 25092026.stl", group="E",
                         date="2026-09-25", demoulded="2026-09-25"),
    "E03_20261002": dict(specimen="E03", file="E03-7Tage-20261002.stl", group="E",
                         date="2026-10-02", demoulded="2026-09-25"),
    # demoulding dates of the Instron batch not recorded here yet (age unknown)
    **{f"EK0{k}_20261002": dict(specimen=f"EK0{k}", file=f"E0{k}-K-20261002.stl", group="EK",
                                date="2026-10-02", demoulded=None)
       for k in range(1, 6)},
    # second WB2.0 batch (scan dates from the VXelements STL headers). The age is
    # the one in the file name: E04/E05 day 5, E06/E07 day 1 and day 7, E08/E09 at
    # demoulding. E06/E07 day 1 (27 Oct) and day 7 (30 Oct) are 3 days apart by the
    # headers, so their demoulding date is not derivable and `age` is given.
    "E04_20261027": dict(specimen="E04", file="E04-day5.stl", group="E",
                         date="2026-10-27", demoulded="2026-10-22"),
    "E05_20261027": dict(specimen="E05", file="E05-day 5.stl", group="E",
                         date="2026-10-27", demoulded="2026-10-22"),
    "E06_20261027": dict(specimen="E06", file="E06day1.stl", group="E",
                         date="2026-10-27", demoulded=None, age=1),
    "E06_20261030": dict(specimen="E06", file="E06-Tag7.stl", group="E",
                         date="2026-10-30", demoulded=None, age=7),
    "E07_20261027": dict(specimen="E07", file="E07day1.stl", group="E",
                         date="2026-10-27", demoulded=None, age=1),
    "E07_20261030": dict(specimen="E07", file="E07-Tag7.stl", group="E",
                         date="2026-10-30", demoulded=None, age=7),
    "E08_20261030": dict(specimen="E08", file="E08-ausschalen.stl", group="E",
                         date="2026-10-30", demoulded="2026-10-30"),
    "E09_20261030": dict(specimen="E09", file="E09-ausschalen.stl", group="E",
                         date="2026-10-30", demoulded="2026-10-30"),
}
if os.path.basename(os.path.normpath(DATA_DIR)) != "WB2-LC3":
    SCAN_REGISTRY = {}                  # the specimens above are this campaign's, another one has its own E01
#: the scans of the 03_JP_Scan paper; figures and tables of any other set are
#: written to Output/ with the set's name appended and never to the paper
PAPER_MODULES = [sid for sid, s in SCAN_REGISTRY.items() if s["group"] == "M"]
GROUPS = {}
for _sid, _s in SCAN_REGISTRY.items():
    GROUPS.setdefault(_s["group"], []).append(_sid)
MODULES = list(PAPER_MODULES)
#: named parts of a group: the two casting batches of the E series (cast in
#: September and in October 2026), for figures one column per scan
SUBSETS = {"E-I": [s for s in GROUPS.get("E", []) if SCAN_REGISTRY[s]["specimen"] in ("E01", "E02", "E03")],
           "E-II": [s for s in GROUPS.get("E", []) if SCAN_REGISTRY[s]["specimen"] not in ("E01", "E02", "E03")]}
#: scans added later (by the scan app) are listed in the campaign's
#: scan_registry.json, same fields; the entries above always win. An added scan
#: gets its label, its age and the half-turn of its specimen from here but no
#: group: the sets of the notebook are the lines above, and a new scan enters
#: them by one more line there.
REGISTRY_FILE = os.path.join(DATA_DIR, "scan_registry.json")
CODE_SCANS = frozenset(SCAN_REGISTRY)


def added_scans():
    """The usable entries of scan_registry.json and a line for each thing that
    could not be used: the file is edited by hand, a typing error costs that
    entry at most, never the import of this module. The problem line of a file
    that does not read at all starts with UNREADABLE."""
    import datetime as _dt
    import json as _json
    name = os.path.basename(REGISTRY_FILE)
    if not os.path.exists(REGISTRY_FILE):
        return {}, []
    try:
        with open(REGISTRY_FILE, encoding="utf-8") as f:
            data = _json.load(f)
        if not isinstance(data, dict):
            raise ValueError("not a table of scans")
    except (OSError, ValueError) as e:
        return {}, [f"UNREADABLE {name}: {e}"]
    good, bad = {}, []
    for sid, s in data.items():
        try:
            if not all(isinstance(s[k], str) and s[k] for k in ("specimen", "file", "group")):
                raise ValueError
            for k in ("date", "demoulded"):
                if s.get(k):
                    _dt.date.fromisoformat(s[k])
            good[sid] = s
        except (KeyError, TypeError, ValueError):
            bad.append(f"{name}: {sid} left out (specimen, file, group as text, dates as yyyy-mm-dd)")
    return good, bad


_added, _problems = added_scans()
for _sid, _s in _added.items():
    SCAN_REGISTRY.setdefault(_sid, _s)
for _line in _problems:
    print("WARNING:", _line)
SCAN_PATHS = {sid: os.path.join(DATA_DIR, "raw", s["file"])
              for sid, s in SCAN_REGISTRY.items()}


def age_days(name):
    """Days from demoulding to the scan: the registry's `age` where the lab
    stated it and the dates do not give it, else from the dates, or None when
    either date is unknown."""
    s = SCAN_REGISTRY.get(name, {})
    if s.get("age") is not None:
        return int(s["age"])
    if not s.get("date") or not s.get("demoulded"):
        return None
    import datetime as _dt
    return (_dt.date.fromisoformat(s["date"]) - _dt.date.fromisoformat(s["demoulded"])).days


def label(name):
    """Display label: specimen and age, E01 d0 = E01 scanned at demoulding."""
    s = SCAN_REGISTRY.get(name)
    if s is None or s["group"] == "M":
        return name
    a = age_days(name)
    return s["specimen"] if a is None else f"{s['specimen']} d{a}"


def resolve(modules=None):
    """A scan set as a list of scan ids: None = the current MODULES, a group
    name ("M", "E", "EK"), a named part of a group (SUBSETS: "E-I", "E-II"),
    or an explicit list."""
    if modules is None:
        return list(MODULES)
    if isinstance(modules, str):
        if modules in GROUPS:
            return list(GROUPS[modules])
        return list(SUBSETS[modules]) if modules in SUBSETS else [modules]
    return list(modules)


def set_tag(modules):
    """File-name suffix of a scan set: "" for the paper set, _<group> for a
    group, the joined group names for a union of whole groups (_M-E-EK),
    the joined ids otherwise."""
    mods = resolve(modules)
    if mods == PAPER_MODULES:
        return ""
    for k, v in SUBSETS.items():
        if v and mods == v:
            return "_" + k
    groups = [g for g, members in GROUPS.items() if set(members) <= set(mods)]
    if groups and sum(len(GROUPS[g]) for g in groups) == len(set(mods)):
        groups.sort(key=lambda g: mods.index(GROUPS[g][0]))
        return "_" + "-".join(groups)
    return "_" + "-".join(mods)


def scan_paths(*groups):
    """{scan id: STL path} of the listed groups, the argument of load_all."""
    return {sid: SCAN_PATHS[sid] for g in groups for sid in GROUPS[g]}


def epoch_pairs(modules=None):
    """(earlier, later) scan ids of every specimen scanned twice in the set."""
    by_spec = {}
    for sid in resolve(modules):
        s = SCAN_REGISTRY.get(sid)
        if s is not None and s.get("date"):
            by_spec.setdefault(s["specimen"], []).append(sid)
    return [tuple(sorted(v, key=lambda n: SCAN_REGISTRY[n]["date"])[:2])
            for v in by_spec.values() if len(v) >= 2]
DEFAULT_KWARGS = dict(
    a=120, b=330, c=80,
    e_x=40, e_y=20,
    gamma=0.524,
    h=15,
    s_width=12.7, s_depth=28,
    layers=[7.5],
)

RESULTS = {}

#: half-width rho of Method 1's box, (1 - rho) theta_0 <= theta <= (1 + rho) theta_0.
#: At 0.15 the fitted h of M2-M4 stopped on the box edge (17.25 mm) while the
#: scans measure 17.8-19.8 mm, so the box is wide and every fit is checked
#: for a parameter on its edge (fit["at_bound"]).
M1_BOUNDS_REL = 0.5


#: module kinds the design can be built as, from the plain slit module to the
#: one with the extended slits and the bolt holes
KINDS = ("TMS", "TMSE", "TMSEB")


# ===================================================================
# method switches: the defaults are the method of the journal paper
# 90_Papers/03_JP_Scan (sections/method.tex), the other value of each is the
# former method, kept as it was. configure() tags every cache with them.
# ===================================================================

#: scan points (Sec. 3.2, end): "vertices" of the cleaned mesh, or
#: "area" = 2e5 points drawn by area from the mesh (former)
SCAN_POINTS = "vertices"
#: floor removal (Sec. 3.2): "hull" = convex hull, floor triangle with the most
#: vertices within D_F, total least squares, triangles within D_F cut, largest
#: component kept (scan.remove_floor_hull); "ransac" = RANSAC plane on the
#: points, points and triangles within 12 mm cut (former)
FLOOR_METHOD = "hull"
#: the band d_F of the floor (Sec. 3.2) [mm]
D_F = 2.0
#: alignment target (Sec. 3.3), also the surface of RMS_ICP and of the rigid
#: deviation: "S0" = the perfect geometry with the tolerance h_z (cast_mesh),
#: "nominal" = the TMSEB catalogue mesh without h_z (former)
ALIGN_TARGET = "S0"
#: coarse alignment (Sec. 3.3): "floor" = the floor fixes the sign of a_s1, two
#: placements (sign of a_s3), no half-turn; "signs4" = four sign patterns, then
#: the half-turn chosen from the deviations (_needs_flip, _flip_like) (former)
COARSE_ALIGNMENT = "floor"
#: free-scale ICP diagnostic (register_scan_similarity): False = not computed
#: (the paper aligns rigidly), True = computed and reported (former)
FREE_SCALE = False
#: mid-surface deviation d_m (Sec. 3.6): "faces" = (d_u + d_l)/2 from the face
#: fields against S_0, the opposite face interpolated at every point
#: (scan.mid_surface_deviation); "pair_decomposition" = facet_pair_decomposition
#: against the nominal mesh less the d_pos of the perfect cast (former)
DM_METHOD = "faces"
#: solid S(p) of the fit (Sec. 3.7): "S0_without_hz" = S_0 built for p with
#: the slots and bolt openings of the formwork, the tolerance facets not
#: lowered (fit_solid); "catalogue" = the TMSEB catalogue solid (former)
FIT_SOLID = "S0_without_hz"
#: reference fit p_hat_0 (Sec. 3.7): "S0_identity" = S_0 sampled by area (2e5
#: points) and fitted at its own pose; "S0_aligned" = the sampled S_0 aligned
#: onto the nominal mesh by ICP, half-turned next to the identity (former)
FIT_REFERENCE = "S0_identity"
#: Jacobian of the fit (Sec. 3.7, Eq. jacobian): "analytic" = exact derivatives of the closed-form facet planes
#: (scan.fit_jacobian), "2-point" = forward differences, one rebuild of S(p) per parameter (former). Not part of the
#: cache tag: on the 14 cached scans both give the same parameters to 2e-5 of their standard deviations
#: (data/WB2-LC3/jacobian_check/compare_fits.json, 28 Nov 2026), so the cached fits stay valid.
FIT_JACOBIAN = "analytic"

#: the switch values of the former method and of the paper's
FORMER_METHOD = dict(SCAN_POINTS="area", FLOOR_METHOD="ransac", D_F=2.0, ALIGN_TARGET="nominal",
                     COARSE_ALIGNMENT="signs4", FREE_SCALE=True, DM_METHOD="pair_decomposition",
                     FIT_SOLID="catalogue", FIT_REFERENCE="S0_aligned")
PAPER_METHOD = dict(SCAN_POINTS="vertices", FLOOR_METHOD="hull", D_F=2.0, ALIGN_TARGET="S0",
                    COARSE_ALIGNMENT="floor", FREE_SCALE=False, DM_METHOD="faces",
                    FIT_SOLID="S0_without_hz", FIT_REFERENCE="S0_identity")


def method_switches():
    """The current values of the method switches."""
    return {k: globals()[k] for k in PAPER_METHOD}


def method_tag():
    """Cache-name part of the method switches: "" for the former method, so
    its caches are read again, "_jp" for the method of the paper, _m<hash>
    for any other combination."""
    switches = method_switches()
    if switches == FORMER_METHOD:
        return ""
    if switches == PAPER_METHOD:
        return "_jp"
    import hashlib
    key = repr(sorted(switches.items()))
    return "_m" + hashlib.md5(key.encode()).hexdigest()[:8]


def configure(kind="TMSEB", verbose=True, **overrides):
    """Set the analytical design the scans are compared against. Call
    from the notebook BEFORE load_all(); any subset of the TMSEB
    parameters may be overridden (the rest keep the campaign defaults),
    and `kind` builds the design as TMS, TMSE or TMSEB (bolt holes only on
    TMSEB).

    Rebuilds the nominal mesh and bolt centres, clears loaded RESULTS,
    and tags all cache files with a hash of the parameter set so results
    computed against different designs never mix. The campaign defaults
    keep untagged cache names. A non-default design computes its own
    alignment and its own h_scan columns in that pose, so nothing it does
    touches the files of another design."""
    global BASE_KWARGS, CACHE_TAG, KIND, _CONFIGURED
    global nominal_mesh, X_nom, faces_nom, tri_face_id_nom, NOMINAL_BOLT_CENTERS
    if kind not in KINDS:
        raise ValueError(f"unknown module kind {kind!r}, one of {KINDS}")
    KIND = kind
    BASE_KWARGS = dict(DEFAULT_KWARGS)
    unknown = set(overrides) - set(DEFAULT_KWARGS)
    if unknown:
        raise TypeError(f"unknown analytical parameters: {sorted(unknown)}")
    BASE_KWARGS.update(overrides)
    if "layers" not in overrides and max(BASE_KWARGS["layers"]) > BASE_KWARGS["h"]:
        BASE_KWARGS["layers"] = [BASE_KWARGS["h"] / 2]   # the campaign's layer lies outside a thin module
    if (KIND, BASE_KWARGS, method_switches()) == _CONFIGURED:
        return BASE_KWARGS                  # same design: the loaded RESULTS stay valid (the scan app's page in the notebook)
    if BASE_KWARGS == DEFAULT_KWARGS and KIND == "TMSEB":
        CACHE_TAG = ""
    else:
        import hashlib
        # a TMSEB design keeps the tag it had before the kind was an input
        key = repr(sorted(BASE_KWARGS.items())) + ("" if KIND == "TMSEB" else KIND)
        CACHE_TAG = "_" + hashlib.md5(key.encode()).hexdigest()[:8]
        if verbose:
            print(f"non-default analytical design (cache tag {CACHE_TAG}): {KIND} "
                  f"{ {k: v for k, v in BASE_KWARGS.items() if DEFAULT_KWARGS[k] != v} }")
    # the method switches: "" for the former method, "_jp" for the paper's
    CACHE_TAG = CACHE_TAG + method_tag()
    nominal_mesh, X_nom, faces_nom, tri_face_id_nom = build_nominal_mesh(
        BASE_KWARGS, kind=KIND, part=0)
    if KIND == "TMSEB":
        _wb = WaterbombModule(**BASE_KWARGS)
        _wb.zero_thickness_module(); _wb.thick_module()
        _wb.compute_translation_vector()
        _wb.thick_module_slits(factor=0.5); _wb.thick_module_slits_extended()
        _wb.thick_module_slits_extended_bolts()
        NOMINAL_BOLT_CENTERS = nominal_bolt_hole_centers(_wb)
    else:
        NOMINAL_BOLT_CENTERS = np.zeros((0, 3))
    RESULTS.clear()
    _CONFIGURED = (KIND, dict(BASE_KWARGS), method_switches())
    return BASE_KWARGS


_CONFIGURED = None
configure()


@contextlib.contextmanager
def _atomic(path):
    """A cache file written in one step: a process killed in the middle (Cancel
    in the scan app, a kernel restart) leaves no cut-short file that a later
    run would read as the result."""
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as f:
            yield f
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _run_isolated(body):
    """Run heavy recomputation in a fresh interpreter so the notebook
    kernel never carries a raw 2-3 M-triangle mesh (memory pressure next
    to VS Code, or a native-library fault, would otherwise kill the
    kernel). The child re-creates this module's configuration."""
    import subprocess
    import waterbomb.symmetric.scan as _sc
    switches = "".join(f"sp.{k} = {v!r}\n" for k, v in method_switches().items())
    code = (
        "import sys, os\n"
        f"sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})\n"
        "import scan_pipeline as sp\n"
        "import waterbomb.symmetric.scan as _sc\n"
        f"_sc.CLOSEST_POINTS = {_sc.CLOSEST_POINTS!r}\n"
        + switches +
        f"sp.configure(kind={KIND!r}, **{ {k: v for k, v in BASE_KWARGS.items()} !r})\n"
        f"sp.SCAN_PATHS.update({dict(SCAN_PATHS)!r})\n"
        + body
    )
    print(f"  [isolated worker] {body.strip().splitlines()[-1][:70]}", flush=True)
    subprocess.run([sys.executable, "-c", code], check=True)


def _progress(stage):
    """Name the stage a computation has reached in the file SCAN_PROGRESS
    points at (the scan app shows it in its status bar); nothing without it.
    Isolated workers inherit the variable, so their stages are reported too."""
    path = os.environ.get("SCAN_PROGRESS")
    if not path:
        return
    import json
    try:
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"stage": stage, "t": time.time()}, f)
        os.replace(path + ".tmp", path)
    except OSError:
        pass


# ===================================================================
# pipeline (cached)
# ===================================================================

#: half-turn about z.  The TMSEB module is point-symmetric in plan, so
#: ICP converges just as well to either of the two poses related by it; the
#: pipeline always keeps the one that puts the half with the larger
#: deviation at y < 0, the lower part of the top view, where the
#: casting position puts the worst of the error.
FLIP_180 = np.diag([-1.0, -1.0, 1.0, 1.0])


def _needs_flip(aligned, n=20_000, seed=0):
    """True when the y > 0 half of the aligned cloud deviates more, on
    mean |distance| to the analytical surface, than the y < 0 half."""
    rng = np.random.default_rng(seed)
    P = aligned[rng.choice(len(aligned), min(n, len(aligned)), replace=False)]
    sd, _, _ = deviation_field(P, nominal_mesh)
    low = P[:, 1] < 0
    return bool(np.abs(sd[~low]).mean() > np.abs(sd[low]).mean())


def _earlier_scan(name):
    """The scan of the same specimen taken last before `name`, or None. A scan
    whose STL is gone and which has no aligned mesh does not count."""
    s = SCAN_REGISTRY.get(name)
    if not s or not s.get("date"):
        return None
    prev = [n for n, t in SCAN_REGISTRY.items()
            if t["specimen"] == s["specimen"] and t.get("date") and t["date"] < s["date"]
            and (os.path.exists(SCAN_PATHS.get(n, ""))
                 or os.path.exists(os.path.join(CACHE_DIR, f"{n}_aligned_decimated{CACHE_TAG}.stl")))]
    return max(prev, key=lambda n: SCAN_REGISTRY[n]["date"]) if prev else None


def _flip_like(aligned, earlier, n=20_000, seed=0):
    """Half-turn for a later scan of a specimen: the one under which the
    cloud aligns better onto the specimen's earlier aligned scan, so one
    module keeps one orientation across its epochs. The y<0 rule of
    _needs_flip decides only the first scan of a specimen; without a
    pronounced deformation it can land either way. ICP runs from both
    half-turns and the lower cost wins: the two design poses can differ by
    a few mm, enough for the unrefined distances to pick the wrong one
    (E03, 2026-10-03)."""
    ref = get_aligned_mesh(earlier)
    rng = np.random.default_rng(seed)
    P = aligned[rng.choice(len(aligned), min(n, len(aligned)), replace=False)]
    costs = [trimesh.registration.icp(P, ref, initial=T0, max_iterations=60,
                                      reflection=False, scale=False)[2]
             for T0 in (np.eye(4), FLIP_180)]
    return bool(costs[1] < costs[0])


def oriented(matrix, r):
    """The ICP pose turned the way process_module decided for this scan."""
    return FLIP_180 @ matrix if r.get("flip_180") else matrix


def process_module(name, seed=0, use_cache=True, isolated=True, verbose=True):
    cache_path = os.path.join(CACHE_DIR, f"{name}_seed{seed}{CACHE_TAG}.pkl")
    if use_cache and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            r = pickle.load(f)
        if verbose:
            print(f"{name}: loaded from cache ({cache_path})")
        return r
    if isolated:
        print(f"{name}: computing the full pipeline in an isolated worker "
              f"(a few minutes)...", flush=True)
        _run_isolated(f"sp.process_module({name!r}, seed={seed}, "
                      f"use_cache=False, isolated=False)")
        if not os.path.exists(cache_path):
            raise RuntimeError(f"{name}: the worker ended without writing {cache_path} "
                               f"(a native library ended the process, see its output above)")
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    r = _process_module_uncached(name, seed=seed)
    with _atomic(cache_path) as f:
        pickle.dump(r, f)
    return r


def _poisson_child(points, vertices, faces, conn):
    m, _ = poisson_reconstruct(points, trimesh.Trimesh(vertices, faces, process=False))
    conn.send((np.asarray(m.vertices), np.asarray(m.faces)))
    conn.close()


def _poisson_safe(aligned, base_mesh, seed, n=80_000, attempts=3):
    """Method 3 in a child process. PoissonRecon ends the whole process
    (exit code 0) when it fails to close an iso-surface loop, which no
    exception catches, so each attempt runs in its own process and a failed
    one is retried on another subsample; attempt 0 is the subsample of
    seed `seed`, the one every earlier scan used. Returns (mesh, attempt)
    or (None, None) when all attempts fail."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    for k in range(attempts):
        rng = np.random.default_rng(seed + k)
        idx = rng.choice(len(aligned), min(n, len(aligned)), replace=False)
        recv, send = ctx.Pipe(duplex=False)
        p = ctx.Process(target=_poisson_child,
                        args=(aligned[idx], np.asarray(base_mesh.vertices),
                              np.asarray(base_mesh.faces), send))
        p.start()
        send.close()
        try:
            out = recv.recv()
        except EOFError:
            out = None
        p.join()
        if out is not None:
            return trimesh.Trimesh(*out, process=False), k
        print(f"  Method 3: Poisson failed on subsample {k}, retrying", flush=True)
    print("  Method 3: Poisson failed on every subsample, comparison left NaN", flush=True)
    return None, None


def free_parameters():
    """The parameters Method 1 fits: the box is relative to the start value, so
    one the design sets to 0 (e_y of a TMS module) stays 0."""
    return tuple(p for p in PARAM_NAMES if BASE_KWARGS[p] != 0)


def _clean_path(name):
    """Disk cache of the cleaned mesh of a scan (floor rule "hull"); it does not
    depend on the design, so it carries no CACHE_TAG."""
    return os.path.join(CACHE_DIR, f"{name}_clean_hull_dF{D_F:g}.npz")


def clean_scan(name, seed=0):
    """Stage 1, paper Sec. 3.2: the cleaned mesh of a scan and its scan points,
    in the frame of the scanner.

    FLOOR_METHOD "hull": debris removed, floor removed by the convex-hull rule
    (scan.clean_scan_mesh), the cleaned mesh stored in CACHE_DIR.
    FLOOR_METHOD "ransac" (former): RANSAC plane on the points, the points and
    the triangles within 12 mm of it cut.
    SCAN_POINTS "vertices": the scan points are the vertices of the cleaned
    mesh; "area" (former): 2e5 points drawn by area.

    Returns dict(mesh = cleaned mesh, points = scan points, scan_info,
    floor_info, floor_normal = n_F pointing from the floor into the module,
    thickness_mesh = the mesh of the former normal-ray thickness)."""
    if FLOOR_METHOD == "hull":
        mesh, scan_info, floor_info = clean_scan_mesh(SCAN_PATHS[name], d_F=D_F,
                                                      cache_path=_clean_path(name))
        floor_normal = np.asarray(floor_info["floor_normal"], dtype=float)
        if SCAN_POINTS == "vertices":
            points = np.asarray(mesh.vertices, dtype=float)
        else:
            points = np.asarray(mesh.sample(200_000, seed=seed))
        return dict(mesh=mesh, points=points, scan_info=scan_info, floor_info=floor_info,
                    floor_normal=floor_normal, thickness_mesh=mesh)

    # former: RANSAC floor, 12 mm cut
    raw_mesh, sample, scan_info = load_scan(SCAN_PATHS[name], n_samples=200_000,
                                            cache=True, seed=seed, force_mesh=True)
    if SCAN_POINTS == "vertices":
        candidates = np.asarray(raw_mesh.vertices, dtype=float)
    else:
        candidates = sample
    points, floor_info = remove_floor_plane(candidates, seed=seed)
    cF = np.asarray(floor_info["floor_centroid"], float)
    nF = np.asarray(floor_info["floor_normal"], float)
    if np.mean((points - cF) @ nF) < 0:
        nF = -nF                                     # from the floor into the module
    mesh = raw_mesh.copy()
    if floor_info.get("floor_detected", True):
        keep = np.abs((mesh.triangles_center - cF) @ nF) > 12.0
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
    return dict(mesh=mesh, points=points, scan_info=scan_info, floor_info=floor_info,
                floor_normal=nF, thickness_mesh=raw_mesh)


def align_mesh():
    """The surface the scans are aligned to and their RMS_ICP and rigid
    deviation are measured against (Sec. 3.3): S_0 (cast_mesh) with
    ALIGN_TARGET "S0", else the nominal mesh without h_z (former)."""
    if ALIGN_TARGET == "S0":
        s0 = cast_mesh()
        if s0 is not None:
            return s0
    return nominal_mesh


def fit_solid(kwargs):
    """The solid S(p) of the fit, paper Sec. 3.7: the module of the design
    parameters p in kwargs, built as S_0 (perfect_geometry: the slots t_slit
    and the bolt openings d_open of the formwork) but without lowering the
    tolerance facets by h_z."""
    from waterbomb.symmetric import module_page
    p = module_page.inputs({**module_page.presets().get("WB2.0", {}),
                            **{k: kwargs[k] for k in PARAM_NAMES}})
    # module_page.model caches by the parameters rounded to 1e-6, finer than the
    # forward-difference steps of the fit: build every solid fresh
    module_page._CACHE.clear()
    wb = module_page.model(p)["wb"]
    return perfect_geometry(wb, cast_design(), lower=False)


def fit_builder():
    """The solid builder fit_parameters uses: fit_solid with FIT_SOLID
    "S0_without_hz" (the formwork casts TMSEB, so only for a TMSEB design with
    CAST), else None, the TMSEB catalogue solid (former)."""
    if FIT_SOLID == "S0_without_hz" and CAST and KIND == "TMSEB":
        return fit_solid
    return None


def fit_mesh(kwargs):
    """The solid of the fit at the parameters kwargs (fit_builder)."""
    builder = fit_builder()
    if builder is None:
        mesh, *_ = build_nominal_mesh(kwargs, kind=KIND)
        return mesh
    return builder(kwargs)


def _process_module_uncached(name, seed=0):
    # Stages 1-6 for one module. Heavy per-module intermediates (the raw
    # scan mesh, full-resolution point clouds) are dereferenced before
    # returning so four modules processed in sequence don't hold four
    # million-triangle meshes in memory at once.
    t_all = time.time()

    t0 = time.time()
    _progress("reading the scan, removing debris and floor")
    clean = clean_scan(name, seed=seed)          # Sec. 3.2, by FLOOR_METHOD and SCAN_POINTS
    raw_mesh = clean["thickness_mesh"]
    points_clean = clean["points"]
    scan_info, floor_info = clean["scan_info"], clean["floor_info"]
    stage1_s = time.time() - t0
    target = align_mesh()                        # S_0 (ALIGN_TARGET "S0") or the nominal mesh

    t0 = time.time()
    _progress("alignment (ICP)")
    if COARSE_ALIGNMENT == "floor":
        # Sec. 3.3: two placements from the floor, no half-turn
        matrix, aligned, icp_rms, candidates = register_scan(
            points_clean, target, seed=seed, coarse="floor", floor_normal=clean["floor_normal"])
        flip_180 = False
        flip_rule = "none (the floor fixes the orientation)"
    else:
        # former: four sign patterns, then the half-turn from the deviations
        matrix, aligned, icp_rms, candidates = register_scan(points_clean, target, seed=seed,
                                                             coarse="signs4")
        earlier = _earlier_scan(name)
        flip_180 = (_needs_flip(aligned, seed=seed) if earlier is None
                    else _flip_like(aligned, earlier, seed=seed))
        flip_rule = "worse half at y<0" if earlier is None else f"as {earlier}"
        if flip_180:
            matrix = FLIP_180 @ matrix
            aligned = aligned * np.array([-1.0, -1.0, 1.0])
    stage2_s = time.time() - t0
    n_scan_points = int(len(aligned))
    if FREE_SCALE:
        # former free-scale diagnostic: reported next to the rigid result, never applied
        scale = register_scan_similarity(points_clean, matrix, target)
    else:
        scale = None
    del points_clean, clean

    sd_rigid, _, _ = deviation_field(aligned, target)
    stats_rigid = deviation_stats(sd_rigid)
    haus_rigid = hausdorff_distance(aligned, target)

    t0 = time.time()
    _progress("Method 1: parameter fit")
    fit = fit_parameters(aligned, BASE_KWARGS, free_params=free_parameters(), kind=KIND,
                         bounds_rel=M1_BOUNDS_REL, seed=seed, builder=fit_builder(),
                         jac=FIT_JACOBIAN)
    if fit["at_bound"]:
        print(f"  {name}: Method 1 stopped on the box edge for {fit['at_bound']}")
    method1_s = time.time() - t0
    # the catalogue mesh at the fitted parameters: Methods 2 and 3 need its facet map
    m1_mesh, X1, faces1, tri_face_id1 = build_nominal_mesh(fit["fitted_kwargs"], kind=KIND)
    # the residual of the fit is measured on the solid that was fitted (Sec. 3.7)
    sd_m1, _, _ = deviation_field(aligned, fit_mesh(fit["fitted_kwargs"]))
    stats_m1 = deviation_stats(sd_m1)

    t0 = time.time()
    _progress("Method 2: facet planes")
    facet_ids, _ = assign_points_to_facets(aligned, m1_mesh, tri_face_id1)
    planes = fit_facet_planes(aligned, facet_ids, faces1)
    X2, n_planes = reconstruct_from_planes(X1, faces1, planes)
    m2_mesh = trimesh.Trimesh(vertices=X2, faces=m1_mesh.faces, process=False)
    orient_outward(m2_mesh)
    method2_s = time.time() - t0
    sd_m2, _, _ = deviation_field(aligned, m2_mesh)
    stats_m2 = deviation_stats(sd_m2)

    placement = facet_placement_deviation(X1, faces1, planes, m1_mesh, tri_face_id1)
    offsets = np.array([v["offset_mm"] for v in placement.values()])
    tilts = np.array([v["tilt_deg"] for v in placement.values()])
    stats_placement = {
        "n_facets": len(placement),
        "mean_offset_mm": float(offsets.mean()),
        "rms_offset_mm": float(np.sqrt((offsets ** 2).mean())),
        "max_abs_offset_mm": float(np.abs(offsets).max()),
        "mean_tilt_deg": float(tilts.mean()), "max_tilt_deg": float(tilts.max()),
    }
    facet_centroids_fit = np.array([planes[f][0] for f in placement])

    # Hub-plane diagnostic: reported, never applied to the registration --
    # whole-cloud ICP is the better-conditioned estimator (verified: hub
    # anchoring roughly tripled the RMS on M1).
    _, hub_info = refine_registration_to_hub_plane(aligned, BASE_KWARGS["e_x"], BASE_KWARGS["e_y"])

    t0 = time.time()
    _progress("Method 3: Poisson surface")
    poisson_mesh, poisson_attempt = _poisson_safe(aligned, m1_mesh, seed)
    method3_s = time.time() - t0
    if poisson_mesh is not None:
        cmp_poisson = compare_reconstructions(poisson_mesh, m2_mesh, n_samples=20_000, seed=seed)
    else:
        cmp_poisson = {k: float("nan") for k in
                       ("mean_signed", "rms", "max_abs", "p95_abs", "std")} | {"n_points": 0}
    del poisson_mesh
    gc.collect()

    fe_path = os.path.join(OUT, f"{name}_as_built{CACHE_TAG}.txt")
    export_fe_surfaces(WaterbombModule(**BASE_KWARGS), X2, faces1, fe_path,
                       layer_name=f"{name}_as_built", prefix=f"{name.lower()}_")

    t0 = time.time()
    _progress("thickness t and orientation")
    pts_t_raw, vals_t_raw, phi_scan_raw, normals_raw = compute_thickness_field(
        raw_mesh, matrix, n_samples=2000, seed=seed)
    (thickness_points, thickness_values, thickness_h_local, thickness_phi_nominal,
     thickness_orientation_dev, thickness_material_dev,
     thickness_orientation_full) = filter_panel_thickness(
        pts_t_raw, vals_t_raw, phi_scan_raw, nominal_mesh, faces_nom, tri_face_id_nom,
        BASE_KWARGS["h"], scan_normals=normals_raw)
    thickness_s = time.time() - t0
    stats_thickness = thickness_deviation_stats(thickness_values, thickness_h_local)
    stats_thickness_material = thickness_deviation_stats(
        thickness_values, thickness_values - thickness_material_dev)
    stats_orientation = {
        "n_points": int(len(thickness_orientation_dev)),
        "mean_deg": float(thickness_orientation_dev.mean()),
        "rms_deg": float(np.sqrt((thickness_orientation_dev ** 2).mean())),
        "max_abs_deg": float(np.abs(thickness_orientation_dev).max()),
        "p95_abs_deg": float(np.percentile(np.abs(thickness_orientation_dev), 95)),
    }
    stats_orientation_full = {
        "n_points": int(len(thickness_orientation_full)),
        "mean_deg": float(thickness_orientation_full.mean()),
        "rms_deg": float(np.sqrt((thickness_orientation_full ** 2).mean())),
        "max_abs_deg": float(np.abs(thickness_orientation_full).max()),
        "p95_abs_deg": float(np.percentile(np.abs(thickness_orientation_full), 95)),
    }
    stats_thickness_naive = thickness_deviation_stats(vals_t_raw, BASE_KWARGS["h"])
    del raw_mesh
    gc.collect()

    t0 = time.time()
    pts_z, vals_z = compute_z_thickness_field(m2_mesh, n_samples=3000, seed=seed)
    z_thickness_s = time.time() - t0
    stats_z_thickness = thickness_deviation_stats(vals_z, BASE_KWARGS["h"])

    t0 = time.time()
    _progress("bolt holes")
    bolt_results = bolt_hole_deviation(aligned, NOMINAL_BOLT_CENTERS)
    bolt_s = time.time() - t0
    bolt_distances = np.array([b["distance_mm"] for b in bolt_results])
    stats_bolts = {
        "n_candidates": len(NOMINAL_BOLT_CENTERS), "n_matched": len(bolt_results),
        "mean_distance_mm": float(bolt_distances.mean()) if len(bolt_distances) else float("nan"),
        "max_distance_mm": float(bolt_distances.max()) if len(bolt_distances) else float("nan"),
    }

    rng2 = np.random.default_rng(seed)
    plot_idx = rng2.choice(len(aligned), min(20_000, len(aligned)), replace=False)
    sd_points = aligned[plot_idx]
    sd_values, _, _ = deviation_field(sd_points, m2_mesh)
    del aligned
    gc.collect()

    return dict(
        name=name, scan_info=scan_info, floor_info=floor_info,
        icp_rms=icp_rms, candidates=candidates, hub_info=hub_info, flip_180=flip_180,
        flip_rule=flip_rule, matrix=matrix, method=method_switches(),
        n_scan_points=n_scan_points,
        scale=scale,
        stats_rigid=stats_rigid, haus_rigid=haus_rigid,
        fit=fit, stats_m1=stats_m1,
        X2=X2, faces1=faces1, m2_faces_tri=m1_mesh.faces, n_planes=n_planes,
        m2_watertight=bool(m2_mesh.is_watertight),
        m2_winding_consistent=bool(m2_mesh.is_winding_consistent),
        m1_volume=float(m1_mesh.volume), m2_volume=float(m2_mesh.volume),
        stats_m2=stats_m2, cmp_poisson=cmp_poisson, poisson_attempt=poisson_attempt,
        fe_path=fe_path,
        stats_thickness=stats_thickness, stats_thickness_naive=stats_thickness_naive,
        stats_thickness_material=stats_thickness_material, stats_orientation=stats_orientation,
        stats_orientation_full=stats_orientation_full,
        thickness_orientation_full=thickness_orientation_full,
        thickness_points=thickness_points, thickness_values=thickness_values,
        thickness_h_local=thickness_h_local,
        thickness_phi_nominal=thickness_phi_nominal,
        thickness_orientation_dev=thickness_orientation_dev,
        thickness_material_dev=thickness_material_dev,
        stats_z_thickness=stats_z_thickness, z_points=pts_z, z_values=vals_z,
        stats_placement=stats_placement, placement_points=facet_centroids_fit,
        placement_offsets=offsets, placement_tilts=tilts,
        bolt_results=bolt_results, stats_bolts=stats_bolts,
        sd_points=sd_points, sd_values=sd_values,
        timings=dict(stage1_s=stage1_s, stage2_s=stage2_s, method1_s=method1_s,
                     method2_s=method2_s, method3_s=method3_s, thickness_s=thickness_s,
                     z_thickness_s=z_thickness_s, bolt_s=bolt_s, total_s=time.time() - t_all),
    )


def _facet_frame(f_idx):
    fp = X_nom[faces_nom[f_idx]]
    n = np.zeros(3)
    for k in range(len(fp)):
        n += np.cross(fp[k], fp[(k + 1) % len(fp)])
    n /= np.linalg.norm(n)
    u_ax = fp[1] - fp[0]; u_ax /= np.linalg.norm(u_ax)
    return {"c": fp.mean(axis=0), "u": u_ax, "v": np.cross(n, u_ax)}


def _positioning_cache_path(name):
    """Disk cache of the positioning fields of one scan (_compute_positioning)."""
    return os.path.join(CACHE_DIR, f"{name}_positioning{CACHE_TAG}.pkl")


def _hz_paths(name):
    """The h_scan columns of one scan, points and values, in the pose of the
    configured design and so tagged like every other cache (the default design
    keeps the plain names raw_hz_check.py writes)."""
    return (os.path.join(OUT, f"{name}_hz_raw_points{CACHE_TAG}.npy"),
            os.path.join(OUT, f"{name}_hz_raw_values{CACHE_TAG}.npy"))


def _compute_positioning(r):
    # Face-resolved decomposition: each wall's upper and lower face gets
    # its own INDEPENDENT second-order (quadratic) deviation model --
    # nothing assumes the two faces' models symmetric or linear; the
    # mid-surface displacement is their average, the thickness change
    # their difference. The d_pos field removes the thickness POINTWISE
    # (opposite face interpolated per point); the fits serve only the
    # per-wall summaries and the bolt-hole correction.
    # Dense, deterministic point set from the cached aligned mesh (not the
    # 20k plotting subsample) so that small and flank facets also reach
    # the per-face minimum point count and get fitted.
    # Saved to _positioning_cache_path and read back on the next run;
    # load_all(recalculate=True) deletes it with the scan's other caches.
    pos_path = _positioning_cache_path(r["name"])
    if os.path.exists(pos_path):
        with open(pos_path, "rb") as f:
            r.update(pickle.load(f))
        sources = (os.path.join(CACHE_DIR, f"{r['name']}_seed0{CACHE_TAG}.pkl"),
                   os.path.join(CACHE_DIR, f"{r['name']}_aligned_decimated{CACHE_TAG}.stl"))
        newer = [src for src in sources
                 if os.path.exists(src) and os.path.getmtime(src) > os.path.getmtime(pos_path)]
        if newer:
            print(f"  WARNING: {r['name']}: {', '.join(map(os.path.basename, newer))} newer "
                  f"than the positioning cache; recalculate=True computes it again")
    elif DM_METHOD == "faces":
        # Sec. 3.4-3.6: the deviations d_u, d_l of the aligned scan points from
        # S_0 and d_m = (d_u + d_l)/2, the opposite face interpolated at every point
        _progress("face fields d_u, d_l and d_m")
        pts = aligned_scan_points(r)
        r["pos_points"] = pts
        d_u, d_l, tri = face_fields(r, triangles=True)
        d_face = np.where(np.isfinite(d_u), d_u, d_l)
        d_m, _ = mid_surface_deviation(pts, d_face, tri, cast_mesh(), h_values=extrusions())
        pos = dict(pos_points=pts, d_face=d_face, d_pos=d_m, d_pos_valid=np.isfinite(d_m),
                   pairs={})
        with _atomic(pos_path) as f:
            pickle.dump(pos, f)
        r.update(pos)
    else:
        # former: facet_pair_decomposition against the nominal mesh
        mesh = get_aligned_mesh(r["name"])
        _progress("positioning fields")
        pts = np.asarray(mesh.sample(200_000, seed=0))
        d_nom, _, _ = deviation_field(pts, nominal_mesh)
        pairs, d_pos, valid = facet_pair_decomposition(
            pts, d_nom, X_nom, faces_nom, nominal_mesh,
            tri_face_id_nom, BASE_KWARGS["h"])
        pos = dict(pos_points=pts, d_nom=d_nom, d_pos=d_pos, d_pos_valid=valid, pairs=pairs)
        with _atomic(pos_path) as f:
            pickle.dump(pos, f)
        r.update(pos)
    # h_scan is measured in the pose of the configured design (raw_hz_check.py
    # for the campaign's), h_analytical is paired with it column by column.
    hz_points, hz_values = _hz_paths(r["name"])
    ana_path = os.path.join(OUT, f"{r['name']}_h_analytical{CACHE_TAG}.npy")
    if not (os.path.exists(hz_points) and os.path.exists(hz_values)):
        _run_isolated(f"import pickle\n"
                      f"r = pickle.load(open({os.path.join(CACHE_DIR, r['name'] + '_seed0' + CACHE_TAG + '.pkl')!r}, 'rb'))\n"
                      f"sp._compute_hz_arrays({r['name']!r}, r)")
        if os.path.exists(ana_path):
            os.remove(ana_path)
    r["hz_raw_points"] = np.load(hz_points)
    r["hz_raw_values"] = np.load(hz_values)
    if os.path.exists(ana_path):
        r["h_analytical"] = np.load(ana_path)
    else:
        _progress("h analytical")
        r["h_analytical"] = h_analytical_field(r["hz_raw_points"])
        with _atomic(ana_path) as f:
            np.save(f, r["h_analytical"])
    cm = cast_mesh()
    if cm is not None:
        cast_path = os.path.join(OUT, f"{r['name']}_h_cast{CACHE_TAG}.npy")
        if os.path.exists(cast_path) and os.path.getmtime(cast_path) >= os.path.getmtime(hz_values):
            r["h_cast"] = np.load(cast_path)
        else:
            _progress("h of the cast module")
            r["h_cast"] = h_analytical_field(r["hz_raw_points"], cm)
            with _atomic(cast_path) as f:
                np.save(f, r["h_cast"])
    for key in ("d_top", "d_bot", "h_trust"):
        pth = os.path.join(OUT, f"{r['name']}_{key}.npy")
        r[key] = np.load(pth) if os.path.exists(pth) else None
    return r


# ===================================================================
# the cast module: the design as the formwork casts it
# ===================================================================

#: True compares every scan with the CAST module of the formwork
#: (5_construction/12_fabrication/scripts/formwork.py module_solid): the upper mould lies
#: dz lower over facets III, VI and VII (FormworkDesign.dz, 3 mm along z), so
#: the cast is designed 3 mm thinner there, the slot is wider (slit part
#: t_slit) and the bolt openings are d_open. Measured on every batch (step of
#: -2.5 mm on those facets, notebook Sec. 4.1). False compares with the plain
#: TMSEB of BASE_KWARGS. Alignment, Method 1 and the h columns are the same
#: either way; only the reference of dh, d_pos and theta changes.
CAST = True
_CAST = {}


def _formwork():
    fw_dir = os.path.join(REPO_ROOT, "5_construction", "12_fabrication", "scripts")      # stage 12 of the public repository
    if fw_dir not in sys.path:
        sys.path.insert(0, fw_dir)
    import formwork
    return formwork


def cast_design():
    """The FormworkDesign the modules were cast with (its defaults = WB 2.0)."""
    return _formwork().FormworkDesign()


def cast_mesh():
    """The perfect geometry S_0 as a trimesh, or None for a kind other than
    TMSEB (the formwork casts TMSEB) or with CAST off: the module with the slots
    and bolt openings of the mold, and the upper faces of the tolerance facets
    lowered by h_z with continuous upper faces (perfect_geometry)."""
    if not CAST or KIND != "TMSEB":
        return None
    if CACHE_TAG not in _CAST:
        from waterbomb.symmetric import module_page
        p = module_page.inputs({**module_page.presets().get("WB2.0", {}),
                                **{k: BASE_KWARGS[k] for k in PARAM_NAMES}})
        wb = module_page.model(p)["wb"]
        _CAST[CACHE_TAG] = perfect_geometry(wb, cast_design())
    return _CAST[CACHE_TAG]


def perfect_geometry(wb, design, reach=8.0, valley=60.0, lower=True):
    """lower=False builds the same solid without lowering the tolerance facets
    by h_z (the solid S(p) of the fit, Sec. 3.7): the module of the mold with
    its slots and bolt openings only.

    S_0: every facet extruded along z by its own distance h_k, with continuous
    upper faces. The upper faces of the tolerance facets lie h_z lower along z,
    and adjacent upper faces meet where their planes intersect, so the upper
    surface has no vertical step at a crease.

    The module of the mold (formwork) is built with its full extrusion h, its
    slots and its bolt openings. For every tolerance facet A, the material above
    its lowered plane is removed over its plan, extended by `reach` mm past its
    edges. Across a convex crease (a ridge) the extension trims the neighbor to
    the line where the two upper planes meet. Across a concave crease (a valley)
    the cut is kept above the upper plane of the neighbor, so that the neighbor
    continues down to that line."""
    from shapely.affinity import scale
    from shapely.geometry import Point
    fw = _formwork()
    M = fw.stage_solid(wb, design.cast, False)
    Xo, Yo, z_min, z_max = fw._outline(wb, design.cast)
    dz = design.dz_map
    big = 1000.0
    fac = {}                                                  # (facet, quarter) -> plan polygon, n, d of the upper face
    for name in fw.FACETS:
        poly, n, d_up = fw._facet_top_polygon(wb, name, design.cast)
        for q, (sx, sy) in fw.QUARTERS.items():
            m = n * np.array([sx, sy, 1.0])
            fac[(name, q)] = (scale(poly, xfact=sx, yfact=sy, origin=(0, 0)), m, d_up - dz.get(name, 0.0) * n[2],
                              d_up)

    def below(key_b, key_a):
        """True where facet B lies below the full upper plane of A: the crease A-B is convex."""
        pb, nb, db, _ = fac[key_b]
        _, na, _, da = fac[key_a]
        c = pb.representative_point()
        z = (db - nb[0] * c.x - nb[1] * c.y) / nb[2]          # on the upper face of B
        return float(na @ np.array([c.x, c.y, z])) < da

    cut = []
    for key_a, (pa, na, da_low, _) in fac.items():
        if not lower:
            break                                             # S(p) of the fit: no tolerance cut
        if dz.get(key_a[0], 0.0) <= 0 or pa.is_empty:
            continue
        adj, bands = [pa], []                                 # adjacent facets; the concave creases (band, B)
        for key_b, (pb, nb, db_low, _) in fac.items():
            if key_b == key_a or pb.is_empty:
                continue
            edge = pa.buffer(0.5, join_style=2).intersection(pb.buffer(0.5, join_style=2))
            if edge.is_empty or edge.area < 5.0:                # a shared crease, not a corner (1 mm wide band)
                continue                                      # not adjacent: never cut
            adj.append(pb)
            if not below(key_b, key_a):
                bands.append((edge.buffer(valley, join_style=2), nb, db_low))   # the whole fill wedge
        from shapely.ops import unary_union
        zone = pa.buffer(reach, join_style=2).intersection(unary_union(adj).buffer(0.01, join_style=2))
        zone = zone.union(pa.buffer(0.01))
        bands = [(bd.intersection(zone), nb, db) for bd, nb, db in bands]
        rest = zone
        for band, _, _ in bands:
            rest = rest.difference(band)
        if not rest.is_empty:                                 # above the lowered plane of A
            cut.append(fw._halfspace(fw._prism(rest, -big, big), na, da_low))
        for band, nb, db_low in bands:                        # near a valley: also above the plane of B
            if band.is_empty:
                continue
            cut.append(fw._halfspace(fw._halfspace(fw._prism(band, -big, big), na, da_low), nb, db_low))
    S = fw.slab(wb, design)
    if S["c_s"] > 0 or design.c_e > 0:
        cut += [fw._mirror(fw.slit_solid(wb, design, S), sx, sy) for sx, sy in fw.QUARTERS.values()]
    if design.cast == "TMSEB":
        for p0, p1 in fw.holes.hole_axes(wb, "E"):
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            cut.append(fw._cylinder(p0 - 5.0 * d, p1 + 5.0 * d, design.d_open / 2.0, 48))
    return fw.to_trimesh(fw._minus(M, cut) ^ fw._box([-Xo, -Yo, z_min - 10.0], [Xo, Yo, z_max + 10.0]))


def cast_reference(recalculate=False, n=200_000, seed=0):
    """What a PERFECT cast gives through the same chain, so a scan is
    compared with it instead of with the plain design: points sampled on the
    cast module and aligned onto the design by register_scan as a scan is,
    then (1) Method 1 fitted to them, theta_cast (the dz layer pulls
    the fitted h down although nothing is wrong), (2) the face-resolved
    decomposition of Sec. 7, d_pos_cast (the dz facets sit -dz n_z / 2 off in
    the mid-surface). Cached in CACHE_DIR/cast_reference<tag>.pkl.

    The alignment is part of the reference: the lowered dz faces pull the
    pose of a perfect cast off the design frame (about 0.8 mm along z), and a
    reference left in the design frame would hand that shift to every scan as
    a d_pos of its own. `matrix` is that pose, design frame of the cast ->
    aligned, and `icp_rms` its residual. The design is symmetric under the
    half-turn about z, so of the two equal poses the one next to the identity
    is kept. A cached reference without `matrix` is of before this step and is
    computed again."""
    cm = cast_mesh()
    if cm is None:
        return None
    path = os.path.join(CACHE_DIR, f"cast_reference_n{n}_s{seed}{CACHE_TAG}.pkl")
    if os.path.exists(path) and not recalculate:
        with open(path, "rb") as f:
            ref = pickle.load(f)
        if "matrix" in ref:
            return ref
    _progress("the cast module through the estimators")
    pts = np.asarray(cm.sample(n, seed=seed))
    if FIT_REFERENCE == "S0_identity":
        # Sec. 3.7: p_hat_0 is the fit of S_0, sampled densely by area, at its
        # own pose (no alignment, no half-turn)
        matrix, icp_rms = np.eye(4), 0.0
    else:
        # former: the sampled S_0 aligned onto the nominal mesh like a scan
        matrix, pts, icp_rms, _ = register_scan(pts, nominal_mesh, seed=seed, coarse="signs4")
        if matrix[0, 0] + matrix[1, 1] < 0:
            matrix = FLIP_180 @ matrix
            pts = pts * np.array([-1.0, -1.0, 1.0])
    fit = fit_parameters(pts, BASE_KWARGS, free_params=free_parameters(), kind=KIND,
                         bounds_rel=M1_BOUNDS_REL, seed=seed, builder=fit_builder(),
                         jac=FIT_JACOBIAN)
    if DM_METHOD == "faces":
        # d_m needs no reference: S_0 holds h_z (Sec. 3.6)
        ref = dict(theta={p: float(fit["fitted_kwargs"][p]) for p in fit["free_params"]},
                   rms_after=fit["rms_after"], matrix=matrix, icp_rms=icp_rms)
        with _atomic(path) as f:
            pickle.dump(ref, f)
        return ref
    d_nom, _, _ = deviation_field(pts, nominal_mesh)
    _, d_pos, valid = facet_pair_decomposition(pts, d_nom, X_nom, faces_nom, nominal_mesh,
                                               tri_face_id_nom, BASE_KWARGS["h"])
    ref = dict(theta={p: float(fit["fitted_kwargs"][p]) for p in fit["free_params"]},
               rms_after=fit["rms_after"], points=pts[valid], d_pos=d_pos[valid],
               matrix=matrix, icp_rms=icp_rms)
    with _atomic(path) as f:
        pickle.dump(ref, f)
    return ref


def theta_reference():
    """The parameters a scan's Method-1 fit is compared with: theta of the
    perfect cast (CAST), else the design theta_0."""
    ref = cast_reference()
    if ref is None:
        return {p: float(BASE_KWARGS[p]) for p in free_parameters()}
    return dict(ref["theta"])


def h_reference(r):
    """The h a scan's columns are compared with: the cast module (CAST),
    else the plain design."""
    return r["h_cast"] if CAST and r.get("h_cast") is not None else r["h_analytical"]


def dh_field(r):
    """(points, h_scan - h_reference) over the columns with a reference."""
    ha = h_reference(r)
    ok = np.isfinite(ha)
    return r["hz_raw_points"][ok], (r["hz_raw_values"] - ha)[ok]


def face_fields(r, recalculate=False, triangles=False):
    """The deviations of the two faces of every facet against S_0 (paper
    Sec. 3.4): each point of the positioning set is projected onto S_0
    (closest_on_surface), and its deviation along the upward normal of the
    nearest face is w_h = d_u on an upper face and w = d_l on a lower face
    (points on vertical faces are left out). Returns (w_h, w), each NaN where
    the point lies on the other face, and with triangles=True also the
    triangle of S_0 of every point. Cached per scan with the S_0 it was
    measured against."""
    path = os.path.join(CACHE_DIR, f"{r['name']}_faces{CACHE_TAG}.npz")
    s0 = cast_mesh()
    sig = np.array([len(s0.faces), round(float(s0.volume), 1)])
    if os.path.exists(path) and not recalculate:
        z = np.load(path)
        if np.array_equal(z["sig"], sig) and (not triangles or "tri" in z):
            if triangles:
                return z["wh"], z["w"], z["tri"]
            return z["wh"], z["w"]
    P = r["pos_points"]
    C, _, tri = closest_on_surface(s0, P)
    n = s0.face_normals[tri]
    up, lo = n[:, 2] > 0.2, n[:, 2] < -0.2
    dev = np.einsum("ij,ij->i", P - C, n * np.sign(n[:, 2])[:, None])   # along the upward normal
    wh, w = np.where(up, dev, np.nan), np.where(lo, dev, np.nan)
    with _atomic(path) as f:
        np.savez(f, wh=wh, w=w, tri=tri, sig=sig)
    if triangles:
        return wh, w, tri
    return wh, w


def wh_field(r):
    """(w_h, valid) over the positioning points: the upper faces."""
    wh, _ = face_fields(r)
    return wh, np.isfinite(wh)


def w_field(r):
    """(w, valid) over the positioning points: the lower faces."""
    _, w = face_fields(r)
    return w, np.isfinite(w)


def dpos_field(r, radius=6.0):
    """(d_pos, valid) of a scan against the reference: with CAST, d_pos less
    the d_pos of the perfect cast at the nearest of its points (within
    `radius`, else not valid)."""
    d, valid = r["d_pos"], r["d_pos_valid"] & np.isfinite(r["d_pos"])
    if DM_METHOD == "faces":
        return d, valid                  # d_m against S_0, which holds h_z (Sec. 3.6)
    ref = cast_reference()
    if ref is None:
        return d, valid
    if "_dpos_cast" not in r:
        from scipy.spatial import cKDTree
        dist, idx = cKDTree(ref["points"]).query(r["pos_points"], distance_upper_bound=radius)
        ok = np.isfinite(dist)
        corr = np.full(len(d), np.nan)
        corr[ok] = d[ok] - ref["d_pos"][idx[ok]]
        r["_dpos_cast"] = corr
    corr = r["_dpos_cast"]
    return corr, valid & np.isfinite(corr)


def h_analytical_field(points, mesh=None):
    """Vertical material extent of the CONFIGURED analytical solid (or of
    `mesh`, the cast module of cast_mesh()) at each point's (x,y) column,
    from the material interval nearest the point's own z (the same wall
    the scan measured). NaN through openings (no crossings) or when
    grazing an exactly-vertical side wall (odd crossing count). Mirrors
    raw_hz_check.py."""
    mesh = nominal_mesh if mesh is None else mesh
    z_top = mesh.bounds[1, 2] + 50.0
    origins = np.column_stack([points[:, 0], points[:, 1],
                               np.full(len(points), z_top)])
    dirs = np.tile([0.0, 0.0, -1.0], (len(points), 1))
    loc, iray, _ = mesh.ray.intersects_location(origins, dirs,
                                                multiple_hits=True)
    h_ana = np.full(len(points), np.nan)
    order = np.argsort(iray, kind="stable")
    iray_s, z_s = iray[order], loc[order][:, 2]
    bounds = np.searchsorted(iray_s, np.arange(len(points) + 1))
    for r_idx in range(len(points)):
        zs = np.sort(z_s[bounds[r_idx]:bounds[r_idx + 1]])[::-1]
        if len(zs) == 0:
            continue
        zs = zs[np.concatenate([[True], np.diff(zs) < -1e-6])]
        if len(zs) % 2 == 1:
            continue
        ivals = zs.reshape(-1, 2)
        pz = points[r_idx, 2]
        d = np.where(pz > ivals[:, 0], pz - ivals[:, 0],
                     np.where(pz < ivals[:, 1], ivals[:, 1] - pz, 0.0))
        k = int(np.argmin(d))
        h_ana[r_idx] = ivals[k, 0] - ivals[k, 1]
    return h_ana


def summarize(r):
    print(f"{r['name']}: scan {r['scan_info']['main_faces']:,} tri "
          f"({r['scan_info']['dropped_fraction']*100:.2f}% debris, "
          f"{r['floor_info']['removed_frac']*100:.1f}% floor removed) | "
          f"icp_rms={r['icp_rms']:.3f} mm | {'turned 180 deg' if r.get('flip_180') else 'as registered'} | "
          f"rms rigid->M1->M2 = {r['stats_rigid']['rms']:.3f} -> {r['stats_m1']['rms']:.3f} -> "
          f"{r['stats_m2']['rms']:.3f} mm | corrected-vertex frac "
          f"{float((r['n_planes']>=3).mean()):.2f} | Poisson-vs-M1+2 rms "
          f"{r['cmp_poisson']['rms']:.3f} mm")
    print(f"  MATERIAL DEVIATION t - h|n_z| (scan normal): mean t="
          f"{r['stats_thickness_material']['mean_thickness']:.2f} mm | dev "
          f"{r['stats_thickness_material']['mean_signed_dev']:+.2f} mm "
          f"(rms {r['stats_thickness_material']['rms_dev']:.2f}, "
          f"p95 {r['stats_thickness_material']['p95_abs_dev']:.2f} mm)")
    hz = r["hz_raw_values"]
    dev = dh_field(r)[1]
    print(f"  h_scan (full-res raw mesh): mean {hz.mean():.2f} mm | "
          f"h_scan - h_{'cast' if CAST else 'analytical'} mean {dev.mean():+.2f} mm "
          f"(p95 {np.percentile(dev, 95):+.2f}, max {dev.max():+.2f}) -- "
          f"the mould-deformation field")
    print(f"  ORIENTATION phi_scan - phi_nominal: mean "
          f"{r['stats_orientation']['mean_deg']:+.2f} deg "
          f"(rms {r['stats_orientation']['rms_deg']:.2f}, "
          f"p95 {r['stats_orientation']['p95_abs_deg']:.2f})")
    print(f"  POSITIONING: mean offset {r['stats_placement']['mean_offset_mm']:+.2f} mm "
          f"(rms {r['stats_placement']['rms_offset_mm']:.2f}) | mean tilt "
          f"{r['stats_placement']['mean_tilt_deg']:.2f} deg over "
          f"{r['stats_placement']['n_facets']} facets")
    sb = r["stats_bolts"]
    print(f"  BOLT HOLES: {sb['n_matched']}/{sb['n_candidates']} matched | "
          f"mean centroid distance {sb['mean_distance_mm']:.2f} mm "
          f"(max {sb['max_distance_mm']:.2f} mm)")


def cache_files(name, seed=0):
    """Every file the pipeline caches for one scan under the configured design:
    pipeline pickle, aligned mesh, positioning fields, full-resolution h arrays.
    The scan is computed when all of them exist. With FLOOR_METHOD "hull" the
    cleaned mesh of Sec. 3.2 is one of them."""
    files = [os.path.join(CACHE_DIR, f"{name}_seed{seed}{CACHE_TAG}.pkl"),
             os.path.join(CACHE_DIR, f"{name}_aligned_decimated{CACHE_TAG}.stl"),
             _positioning_cache_path(name),
             *_hz_paths(name),
             os.path.join(OUT, f"{name}_h_analytical{CACHE_TAG}.npy")]
    if FLOOR_METHOD == "hull":
        files.append(_clean_path(name))
    return files


def load_all(scans=None, recalculate=False, use_cache=True, seed=0,
             verbose=True, default=True):
    """Process (or load from cache) the listed scans and derive the
    positioning fields. Fills and returns the module-level RESULTS dict.

    scans        {name: stl_path} -- new scans can be added at any time;
                 relative paths resolve against the WB2-LC3 folder. Each
                 scan is computed once and cached under its name
                 (pipeline pickle, aligned mesh, positioning fields,
                 full-resolution h arrays); a scan with no cache is
                 computed automatically,
                 including its full-res h_scan/h_analytical extraction.
                 A group name ("M", "E", "EK") stands for the
                 registered scans of that group.
    recalculate  True ignores AND refreshes every cache of the listed
                 scans (full recomputation from the raw STLs).
    default      True makes the listed scans the default set of every
                 table and figure (MODULES); False only loads them, so a
                 further group can be added without changing what the
                 figures of the paper set show."""
    global MODULES
    if isinstance(scans, str):
        scans = scan_paths(scans)
    names = list(MODULES) if scans is None else list(scans)
    if scans is not None:
        for n, pth in scans.items():
            if not os.path.isabs(pth):
                pth = os.path.join(BASE_DIR, pth)
            SCAN_PATHS[n] = pth
        if default:
            MODULES = list(names)
    for name in names:
        if not os.path.exists(SCAN_PATHS[name]):
            raise FileNotFoundError(f"{name}: scan not found at "
                                    f"{SCAN_PATHS[name]}")
        if recalculate:
            for f in cache_files(name, seed):
                if os.path.exists(f):
                    os.remove(f)
        elif not use_cache and os.path.exists(_positioning_cache_path(name)):
            os.remove(_positioning_cache_path(name))
        RESULTS[name] = _compute_positioning(process_module(
            name, seed=seed, use_cache=use_cache and not recalculate, verbose=verbose))
        if verbose:
            summarize(RESULTS[name])
    return RESULTS


#: spacing of the plan grid of vertical lines, as a fraction of the
#: thickening parameter h, so the density follows the module
LINE_SPACING_H = 0.5


def _line_crossings(mesh, xy, z_top):
    """Every crossing of the vertical lines at the plan points xy with
    `mesh`, per line: (z descending, upward normal) arrays."""
    origins = np.column_stack([xy, np.full(len(xy), z_top)])
    dirs = np.tile([0.0, 0.0, -1.0], (len(xy), 1))
    loc, iray, itri = mesh.ray.intersects_location(origins, dirs, multiple_hits=True)
    up = mesh.face_normals[itri, 2] > 0
    order = np.lexsort((-loc[:, 2], iray))
    iray, z, up = iray[order], loc[order, 2], up[order]
    b = np.searchsorted(iray, np.arange(len(xy) + 1))
    return [(z[b[k]:b[k + 1]], up[b[k]:b[k + 1]]) for k in range(len(xy))]


def _walls(z, up=None):
    """The walls a vertical line crosses, as (top, bottom) rows. For the
    closed S_0 (up None) the crossings alternate entry and exit; for the
    open scan a wall is an upward-facing crossing followed directly by a
    downward-facing one, so a missing face leaves no wall."""
    if len(z) < 2:
        return np.empty((0, 2))
    keep = np.concatenate([[True], np.diff(z) < -1e-6])
    z = z[keep]
    if up is None:
        return z.reshape(-1, 2) if len(z) % 2 == 0 else np.empty((0, 2))
    up = up[keep]
    i = np.flatnonzero(up[:-1] & ~up[1:])
    return np.column_stack([z[i], z[i + 1]])


def vertical_line_thickness(mesh, s0, h, spacing_h=LINE_SPACING_H):
    """Thickness along z on a plan grid of vertical lines (Sec. 4.4).

    Every line cuts the perfect geometry s0 into walls (entry, exit) and
    the aligned scan mesh into walls (upward face, then downward face).
    Each wall of s0 is paired with the one wall of the scan it overlaps
    along z; a wall of s0 that overlaps none (a hole of the scan) or two
    is skipped. Returns the upper scan crossings (x, y, z), their vertical
    extents |z_h - z| and the extents h_k of the paired walls of s0."""
    lo, hi = s0.bounds[:, :2]
    s = spacing_h * h
    gx = np.arange(lo[0] + 0.5 * s, hi[0], s)
    gy = np.arange(lo[1] + 0.5 * s, hi[1], s)
    xy = np.column_stack([a.ravel() for a in np.meshgrid(gx, gy)])
    z_top = max(s0.bounds[1, 2], mesh.bounds[1, 2]) + 50.0
    c0, cs = _line_crossings(s0, xy, z_top), _line_crossings(mesh, xy, z_top)
    pts, hs, hk = [], [], []
    for k in range(len(xy)):
        w0 = _walls(c0[k][0])
        if not len(w0):
            continue
        ws = _walls(*cs[k])
        for t0, b0 in w0:
            m = np.flatnonzero((ws[:, 1] < t0) & (ws[:, 0] > b0)) if len(ws) else []
            if len(m) != 1:
                continue
            t, b = ws[m[0]]
            pts.append([xy[k, 0], xy[k, 1], t]); hs.append(t - b); hk.append(t0 - b0)
    return np.array(pts).reshape(-1, 3), np.array(hs), np.array(hk)


def _compute_hz_arrays(name, r, seed=0):
    """Full-resolution thickness along z for a scan whose arrays are
    missing (a newly added scan, or after recalculate=True): raw mesh,
    floor guard, archived-pose registration, then the plan grid of
    vertical lines of vertical_line_thickness against S_0 (cast_mesh)."""
    print(f"{name}: computing full-resolution thickness arrays "
          f"(one-off, a few minutes)...")
    _progress("h scan (vertical lines)")
    if "matrix" in r:
        # the cleaned mesh of Sec. 3.2 in the pose the pipeline stored
        mesh = clean_scan(name, seed=seed)["mesh"]
        mesh.apply_transform(r["matrix"])
    else:
        # former pickle without its pose: 12 mm floor cut, registration repeated
        mesh, points, _ = load_scan(SCAN_PATHS[name], cache=True, seed=seed,
                                    force_mesh=True)
        pts_clean = points
        if r["floor_info"].get("floor_detected", True):
            cF = np.asarray(r["floor_info"]["floor_centroid"], float)
            nF = np.asarray(r["floor_info"]["floor_normal"], float)
            keep = np.abs((mesh.triangles_center - cF) @ nF) > 12.0
            mesh.update_faces(keep)
            mesh.remove_unreferenced_vertices()
            pts_clean = points[np.abs((points - cF) @ nF) > 12.0]
        matrix, _, icp_rms, _ = register_scan(pts_clean, nominal_mesh, seed=seed, coarse="signs4")
        assert abs(icp_rms - r["icp_rms"]) < 1e-3
        mesh.apply_transform(oriented(matrix, r))
    s0 = cast_mesh()
    if s0 is None:
        s0 = nominal_mesh
    pts, hs, hk = vertical_line_thickness(mesh, s0, BASE_KWARGS["h"])
    hz_points, hz_values = _hz_paths(name)
    with _atomic(hz_points) as f:
        np.save(f, pts)
    with _atomic(hz_values) as f:
        np.save(f, hs)
    if s0 is not nominal_mesh:
        with _atomic(os.path.join(OUT, f"{name}_h_cast{CACHE_TAG}.npy")) as f:
            np.save(f, hk)


def extrusions():
    """The extrusions h_k along z of S_0 (paper eq. hk): h, and h - h_z on the
    tolerance facets."""
    h = float(BASE_KWARGS["h"])
    h_z = max(dz_facets().values()) if CAST and KIND == "TMSEB" else 0.0
    return [h, h - h_z]


def _pipeline_result(name):
    """The pipeline result of a scan: from RESULTS, else from its cached pickle
    (process_module, computed when missing)."""
    if name in RESULTS:
        return RESULTS[name]
    return process_module(name, verbose=False)


def aligned_scan_points(r):
    """The scan points of Sec. 3.2 (clean_scan) moved by the stored pose of
    the alignment, x_j = R x_s,j + m (Sec. 3.3)."""
    if "matrix" not in r:
        raise KeyError(f"{r['name']}: the pipeline result has no stored pose; "
                       f"recalculate the scan")
    points = clean_scan(r["name"])["points"]
    return trimesh.transform_points(points, r["matrix"])


def get_aligned_full_mesh(name):
    """The cleaned full-resolution scan mesh (Sec. 3.2) in its aligned pose,
    the mesh of the assembly (Sec. 3.8). Not cached: it is the stored cleaned
    mesh moved by the stored pose."""
    r = _pipeline_result(name)
    if "matrix" not in r:
        raise KeyError(f"{name}: the pipeline result has no stored pose; recalculate the scan")
    mesh = clean_scan(name)["mesh"]
    mesh.apply_transform(r["matrix"])
    return mesh


def _r(name):
    if name not in RESULTS:
        raise KeyError(f"{name} not loaded -- call scan_pipeline.load_all() first")
    return RESULTS[name]


def get_aligned_mesh(name, isolated=True):
    """The raw scan mesh, floor-stripped, transformed into the design
    frame with the archived pose (drift asserted), decimated to 100k
    triangles, cached to Output/cache/."""
    path = os.path.join(CACHE_DIR, f"{name}_aligned_decimated{CACHE_TAG}.stl")
    if os.path.exists(path):
        return trimesh.load(path, process=False)
    if isolated:
        # the worker reads the cached pipeline pickle only: load_all would
        # derive the positioning fields, which need this very mesh
        _run_isolated(f"sp.RESULTS[{name!r}] = sp.process_module({name!r})\n"
                      f"sp.get_aligned_mesh({name!r}, isolated=False)")
        return trimesh.load(path, process=False)
    c = _r(name)
    _progress("aligned mesh")
    if "matrix" in c:
        # the cleaned mesh of Sec. 3.2 in the pose the pipeline stored
        mesh = clean_scan(name)["mesh"]
        mesh.apply_transform(c["matrix"])
    else:
        # former pickle without its pose: 12 mm floor cut, registration repeated
        mesh, points, _ = load_scan(SCAN_PATHS[name],
                                    cache=True, seed=0, force_mesh=True)
        pts_clean = points
        if c["floor_info"].get("floor_detected", True):
            cF = np.asarray(c["floor_info"]["floor_centroid"], float)
            nF = np.asarray(c["floor_info"]["floor_normal"], float)
            keep = np.abs((mesh.triangles_center - cF) @ nF) > 12.0
            mesh.update_faces(keep)
            mesh.remove_unreferenced_vertices()
            pts_clean = points[np.abs((points - cF) @ nF) > 12.0]
        matrix, _, icp_rms, _ = register_scan(pts_clean, nominal_mesh, seed=0, coarse="signs4")
        assert abs(icp_rms - c["icp_rms"]) < 1e-3
        mesh.apply_transform(oriented(matrix, c))
    mesh = decimate_mesh(mesh, target_triangles=100_000)
    with _atomic(path) as f:
        mesh.export(f, file_type="stl")
    return mesh


# ===================================================================
# numeric checks (referenced from the notebook's methods text)
# ===================================================================

def check_sign_cosets():
    """The 4 proper sign candidates split into 2 cosets of {I, MxMy}:
    each candidate's symmetry partner is also a candidate."""
    signs = _sign_combinations()
    MxMy = np.diag([-1., -1., 1.])
    print("sign candidates:", [s.diagonal().tolist() for s in signs])
    cosets, seen = [], set()
    for i, s in enumerate(signs):
        if i in seen:
            continue
        partner = s @ MxMy
        j = next(k for k, t in enumerate(signs) if np.allclose(t, partner))
        cosets.append((i, j)); seen.update([i, j])
    print("cosets of {I, Mx My} (same-cost pairs):",
          [(signs[i].diagonal().tolist(), signs[j].diagonal().tolist()) for i, j in cosets])


def check_facet_tilt_split():
    """The trimodal facet-tilt split behind h_local = h*|n_z|."""
    h_local, is_panel, _, _ = facet_thickness_reference(X_nom, faces_nom, BASE_KWARGS["h"])
    print("n facets:", len(faces_nom))
    print("side-wall facets (excluded):", (~is_panel).sum())
    print("panel facets:", is_panel.sum())
    ph = h_local[is_panel]
    for lo, hi in [(0, 8), (8, 13), (13, 15.5)]:
        print(f"  h_local in [{lo},{hi}) mm: {((ph >= lo) & (ph < hi)).sum()} facets")


def positioning_summary(modules=None):
    """Face-resolved positioning per module: independent per-face fits,
    mid-surface offsets and tilts, thickness gradients, and the measured
    (not assumed) symmetry between the two faces' gradients."""
    for name in resolve(modules):
        r = _r(name)
        prs = list(r["pairs"].values())
        if not prs:
            print(f"{name}: no fitted wall pairs"); continue
        s_off = np.array([p["s_mean"] for p in prs])
        tilt = np.array([p["tilt_pos_deg"] for p in prs])
        dtm = np.array([p["dt_mean"] for p in prs])
        dtg = np.array([p["dt_grad_mag"] for p in prs])
        sym = np.array([p["face_symmetry_cos"] for p in prs])
        sym = sym[np.isfinite(sym)]
        dp, va = dpos_field(r)
        print(f"{name}: {len(prs)} wall pairs (independent per-face fits)")
        print(f"    mid-surface OFFSET s: mean {s_off.mean():+.2f} mm, "
              f"rms {np.sqrt((s_off**2).mean()):.2f}, max|.| {np.abs(s_off).max():.2f}")
        print(f"    corrected TILT arctan|grad s|: mean {tilt.mean():.2f} deg, "
              f"max {tilt.max():.2f}")
        print(f"    THICKNESS from the faces: dt mean {dtm.mean():+.2f} mm | "
              f"|grad dt| median {np.median(dtg)*100:.2f} mm/100mm")
        print(f"    face-gradient symmetry cos(g_up, -g_lo): median "
              f"{np.median(sym):+.2f} ({100*np.mean(sym < 0.7):.0f}% of pairs "
              f"below 0.7 -- the faces deform independently)")
        rq = np.array([p["resid_rms"] for p in prs])
        curv = np.array([np.abs(np.linalg.eigvalsh(p["dt_curv"])).max() for p in prs])
        bow = np.array([np.abs(np.linalg.eigvalsh(p["s_curv"])).max() for p in prs])
        print(f"    model order {prs[0]['order']}: face residual rms {rq.mean():.2f} mm | "
              f"dt-curvature sagitta {np.median(curv) * 1250:.2f} mm/100mm | "
              f"mid-surface bowing {np.median(bow) * 1250:.2f} mm/100mm")
        print(f"    positioning field d_pos: mean {dp[va].mean():+.2f} mm, "
              f"rms {np.sqrt((dp[va]**2).mean()):.2f} (n={int(va.sum())})")


# ===================================================================
# tables
# ===================================================================

def registration_robustness_table(modules=None):
    rows = []
    for name in resolve(modules):
        for c in _r(name)["candidates"]:
            rows.append({"module": name, "sign": str(c["sign"]),
                         "icp_rms_mm": float(np.sqrt(c["cost"]))})
    df = pd.DataFrame(rows)
    print(df.pivot(index="sign", columns="module", values="icp_rms_mm").round(3))
    df.to_csv(os.path.join(OUT, f"registration_robustness{set_tag(modules)}.csv"), index=False)
    return df


def method_comparison_table(verbose=True, modules=None):
    rows = []
    for name in resolve(modules):
        r = _r(name)
        rows.append({
            "module": name,
            "rigid_rms": r["stats_rigid"]["rms"], "rigid_p95": r["stats_rigid"]["p95_abs"],
            "rigid_hausdorff": r["haus_rigid"]["hausdorff"],
            "method1_rms": r["stats_m1"]["rms"],
            "method2_rms": r["stats_m2"]["rms"],
            "method2_corrected_frac": float((r["n_planes"] >= 3).mean()),
            "method2_watertight": r["m2_watertight"],
            "poisson_vs_method12_rms": r["cmp_poisson"]["rms"],
            "poisson_vs_method12_p95": r["cmp_poisson"]["p95_abs"],
            "scan_dropped_frac": r["scan_info"]["dropped_fraction"],
            "floor_removed_frac": r["floor_info"]["removed_frac"],
        })
    df = pd.DataFrame(rows).set_index("module")
    if verbose:
        print(df.round(4))
    df.to_csv(os.path.join(OUT, f"method_comparison{set_tag(modules)}.csv"))
    return df


def placement_table(modules=None):
    df = pd.DataFrame({name: _r(name)["stats_placement"] for name in resolve(modules)}).T
    print(df.round(3))
    df.to_csv(os.path.join(OUT, f"placement_table{set_tag(modules)}.csv"))
    return df


def bolt_tables(modules=None):
    mods = resolve(modules)
    df = pd.DataFrame([_r(name)["stats_bolts"] for name in mods], index=mods)
    print(df)
    df.to_csv(os.path.join(OUT, f"bolt_hole_table{set_tag(modules)}.csv"))
    detail = []
    for name in mods:
        for b in _r(name)["bolt_results"]:
            detail.append({"module": name, "nominal_x": b["nominal"][0],
                           "nominal_y": b["nominal"][1], "nominal_z": b["nominal"][2],
                           "distance_mm": b["distance_mm"],
                           "n_ring_points": b["n_ring_points"]})
    pd.DataFrame(detail).to_csv(os.path.join(OUT, f"bolt_hole_detail_table{set_tag(modules)}.csv"),
                                index=False)
    print(f"per-hole detail saved ({len(detail)} matched holes across all modules)")
    return df


def hub_table(modules=None):
    df = pd.DataFrame({name: _r(name)["hub_info"] for name in resolve(modules)}).T
    print(df)
    df.to_csv(os.path.join(OUT, f"hub_diagnostic_table{set_tag(modules)}.csv"))
    return df


def thickness_tables(modules=None):
    tables = {
        "orientation_table": ("orientation deviation phi_scan - phi_nominal (deg)",
                              "stats_orientation"),
        "orientation_full_table": ("azimuth-complete arccos|n_scan.n_nominal| (deg)",
                                   "stats_orientation_full"),
        "thickness_table_material": ("MATERIAL deviation t - h|n_z| at the scan normal (primary)",
                                     "stats_thickness_material"),
        "thickness_table": ("naive t - h|n_z| at the nominal normal (diagnostic)",
                            "stats_thickness"),
        "z_thickness_table": ("Z-direction h_z vs h (reconstructed mesh)",
                              "stats_z_thickness"),
        "thickness_table_naive": ("flat h=15 reference (do not use for conclusions)",
                                  "stats_thickness_naive"),
    }
    out = {}
    for stem, (label, key) in tables.items():
        df = pd.DataFrame({name: _r(name)[key] for name in resolve(modules)}).T
        print(f"{label}:")
        print(df.round(3)); print()
        df.to_csv(os.path.join(OUT, f"{stem}{set_tag(modules)}.csv"))
        out[stem] = df
    return out


def parameter_table(modules=None):
    mods = resolve(modules)
    fits = [_r(name)["fit"] for name in mods]
    cms = cross_module_stats(fits)
    ref = theta_reference()
    rows = []
    for p in PARAM_NAMES:
        row = {"param": p, "nominal": BASE_KWARGS[p], "cast": ref.get(p, BASE_KWARGS[p]),
               "cross_module_mean": cms[p]["mean"], "cross_module_std": cms[p]["std"],
               "cross_module_cv_%": cms[p]["cv"] * 100 if cms[p]["cv"] == cms[p]["cv"]
               else float("nan")}
        for name, f in zip(mods, fits):
            i = f["free_params"].index(p)
            row[f"{name}_fit"] = f["param_values"][i]
            row[f"{name}_std"] = f["param_std"][i]
        rows.append(row)
    df = pd.DataFrame(rows).set_index("param")
    print(df.round(4))
    df.to_csv(os.path.join(OUT, f"parameter_table{set_tag(modules)}.csv"))
    return df


def fe_export_paths(modules=None):
    for name in resolve(modules):
        print(name, "->", _r(name)["fe_path"])


# ===================================================================
# cross-sections through the aligned scan
# ===================================================================

SECTION_STATIONS = [-300, -200, -100, 0, 100, 200, 300]
SECTION_MARKS = [-250, -170, -135, -60, 0, 60, 135, 170, 250]


def _cut_segments(mesh, y0):
    import trimesh as _tm
    seg = _tm.intersections.mesh_plane(mesh, plane_normal=[0, 1, 0],
                                       plane_origin=[0, y0, 0])
    if len(seg) == 0:
        return np.zeros((0, 2, 2))
    return np.stack([seg[:, :, 0], seg[:, :, 2]], axis=-1)


def _cut_crossings(segs, x0):
    zs = []
    for (p, q) in segs:
        (x1, z1), (x2, z2) = p, q
        if (x1 - x0) * (x2 - x0) <= 0 and abs(x2 - x1) > 1e-12:
            t = (x0 - x1) / (x2 - x1)
            zs.append(z1 + t * (z2 - z1))
    return np.sort(np.asarray(zs))


def _cut_across(segs, x0):
    """(vertical extent, across-wall thickness) at x0, or None."""
    zs = _cut_crossings(segs, x0)
    if len(zs) < 2:
        return None
    v = zs[-1] - zs[0]
    za, zb = _cut_crossings(segs, x0 - 4), _cut_crossings(segs, x0 + 4)
    slope = (zb[-1] - za[-1]) / 8.0 if len(za) and len(zb) else 0.0
    return v, v * float(np.cos(np.arctan(abs(slope))))


def section_thickness_table(stations=None, marks=None, modules=None):
    """Build Output/section_thickness.csv: one row per module x section
    plane x marked x position, with the design and scan across-wall
    thicknesses (Eq. acrosswall) and the scan's vertical extent.

    `stations` is the list of y positions to cut at, e.g.
    [-200, -100, 0, 100, 200]; default SECTION_STATIONS. `marks` is
    the list of x positions where the across-wall thickness is
    measured on every cut; default SECTION_MARKS. `modules` is the scan
    set (default MODULES); a set other than the paper's writes
    section_thickness_<set>.csv."""
    stations = SECTION_STATIONS if stations is None else list(stations)
    marks = SECTION_MARKS if marks is None else list(marks)
    mods = resolve(modules)
    csv_path = os.path.join(OUT, f"section_thickness{set_tag(modules)}.csv")
    rows = []
    for name in mods:
        mesh = get_aligned_mesh(name)
        for y0 in stations:
            segs_s = _cut_segments(mesh, y0)
            segs_n = _cut_segments(nominal_mesh, y0)
            for x0 in marks:
                d = _cut_across(segs_n, x0)
                s = _cut_across(segs_s, x0)
                if d is None or s is None:
                    continue
                rows.append({
                    "module": name, "y_station": y0, "x_mark": x0,
                    "design_across_mm": round(d[1], 2),
                    "scan_across_mm": round(s[1], 2),
                    "scan_vertical_mm": round(s[0], 2),
                    "dev_mm": round(s[1] - d[1], 2),
                })
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"{os.path.basename(csv_path)}: {len(df)} marks across "
          f"{len(mods)} modules x {len(stations)} section planes | "
          f"scan-design deviation mean {df['dev_mm'].mean():+.2f} mm, "
          f"max {df['dev_mm'].max():+.2f} mm")
    return df


# ===================================================================
# further scans: one row per scan, and the change between two epochs
# ===================================================================

def scan_overview_table(modules=None):
    """One row per scan with the numbers that compare specimens and
    batches: alignment, the three methods, h_scan against h_analytical,
    material thickness, positioning, orientation, bolt holes and the
    Method-1 parameters. Written to scan_overview<set>.csv."""
    rows = []
    for name in resolve(modules):
        r = _r(name)
        s = SCAN_REGISTRY.get(name, {})
        hz = r["hz_raw_values"]
        dh = dh_field(r)[1]
        dpv, dpok = dpos_field(r)
        dp = dpv[dpok]
        fk = r["fit"]["fitted_kwargs"]
        rows.append({
            "scan": name, "label": label(name), "group": s.get("group", ""),
            "specimen": s.get("specimen", name), "date": s.get("date"),
            "age_d": age_days(name),
            "icp_rms": r["icp_rms"], "turned_180": bool(r.get("flip_180")),
            "floor_removed_%": 100 * r["floor_info"]["removed_frac"],
            "rms_rigid": r["stats_rigid"]["rms"], "rms_m1": r["stats_m1"]["rms"],
            "rms_m2": r["stats_m2"]["rms"],
            "h_scan_mean": float(hz.mean()), "dh_mean": float(dh.mean()),
            "dh_p95": float(np.percentile(dh, 95)), "dh_max": float(dh.max()),
            "dt_material_mean": r["stats_thickness_material"]["mean_signed_dev"],
            "d_pos_rms": float(np.sqrt((dp ** 2).mean())),
            "dphi_mean_deg": r["stats_orientation"]["mean_deg"],
            "bolt_mean_mm": r["stats_bolts"]["mean_distance_mm"],
            "bolts_matched": r["stats_bolts"]["n_matched"],
            **{f"fit_{p}": (np.degrees(fk[p]) if p == "gamma" else fk[p])
               for p in PARAM_NAMES},
            "fit_at_bound": ",".join(r["fit"]["at_bound"]),
        })
    df = pd.DataFrame(rows).set_index("scan")
    df.to_csv(os.path.join(OUT, f"scan_overview{set_tag(modules)}.csv"))
    return df


#: scan-to-scan results of epoch_change, keyed by (earlier, later); every
#: result is also pickled to CACHE_DIR (_epoch_cache_path)
EPOCHS = {}


def _epoch_cache_path(first, second, n_points, cover, pair_radius, k_pair, seed):
    """Disk cache of one epoch_change result. The settings are part of the
    name, so a call with other settings never reads a result computed with
    different ones."""
    tag = f"n{n_points}_c{cover:g}_r{pair_radius:g}_k{k_pair}_seed{seed}"
    return os.path.join(CACHE_DIR, f"epoch_{first}_{second}_{tag}{CACHE_TAG}.pkl")


def _epoch_sources(name):
    """The cached files of one scan that an epoch_change result is computed
    from (pipeline pickle, aligned mesh, full-resolution h arrays)."""
    return (os.path.join(CACHE_DIR, f"{name}_seed0{CACHE_TAG}.pkl"),
            os.path.join(CACHE_DIR, f"{name}_aligned_decimated{CACHE_TAG}.stl"),
            *_hz_paths(name))


def epoch_change(first, second, n_points=60_000, cover=5.0, pair_radius=15.0, k_pair=6,
                 seed=0, recalculate=False):
    """Change of one specimen between two scans, `first` (earlier) and
    `second` (later), both already aligned to the design.

    The later aligned scan is aligned rigidly onto the earlier one by ICP,
    started from the identity and from the half-turn about z; the lower
    cost wins, and `turned` records whether the two scans had been put
    into the design frame in opposite half-turns (the half-turn rule of
    process_module decides per scan). On the later scan's points, mapped
    into the earlier frame:
    - d_change = signed distance to the earlier scan surface (positive =
      later surface outside the earlier one); points farther than `cover`
      mm have no counterpart in the earlier scan (not captured there) and
      are dropped, their share reported;
    - dh = h_scan(later) - h_scan(earlier) at the later scan's
      full-resolution h columns, the earlier field interpolated there by
      inverse-distance weights over its `k_pair` nearest columns within
      `pair_radius` mm in 3D (3D keeps walls that overlap in plan apart;
      the columns are random samples about 11 mm apart, so a
      nearest-column match alone would pair only a few).
    Also the Method-1 parameter change and the rigid motion between the
    two scans' design poses, and for k3d_epoch_change the ICP transform `T`
    (later -> earlier frame), the `cover` bound and `vertex_d`, the signed
    distance of every vertex of the later aligned mesh mapped by T.

    Every computed result is pickled to CACHE_DIR. recalculate=False reads
    that cache when it exists (computed and cached once when it does not)
    and warns when a cache file of either scan is newer than it;
    recalculate=True computes again and overwrites it. Stored in
    EPOCHS[(first, second)]."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    path = _epoch_cache_path(first, second, n_points, cover, pair_radius, k_pair, seed)
    title = f"{label(first)} to {label(second)}"
    if not recalculate and os.path.exists(path):
        with open(path, "rb") as f:
            res = pickle.load(f)
        _epoch_flags(res["facets"], res["walls"])
        print(f"{title}: loaded from cache ({path})")
        newer = [n for n in (first, second)
                 if any(os.path.exists(src) and os.path.getmtime(src) > os.path.getmtime(path)
                        for src in _epoch_sources(n))]
        if newer:
            print(f"  WARNING: the caches of {' and '.join(newer)} are newer than this one; "
                  f"recalculate=True computes it again")
        EPOCHS[(first, second)] = res
        return res
    print(f"{title}: computing the scan-to-scan change (1-2 min)...", flush=True)
    mA, mB = get_aligned_mesh(first), get_aligned_mesh(second)
    rA, rB = _r(first), _r(second)
    pB = np.asarray(mB.sample(n_points, seed=seed))
    rng = np.random.default_rng(seed)
    sub = pB[rng.choice(len(pB), min(20_000, len(pB)), replace=False)]
    best = None
    for turned, T0 in ((False, np.eye(4)), (True, FLIP_180)):
        T, _, cost = trimesh.registration.icp(sub, mA, initial=T0, max_iterations=60,
                                              reflection=False, scale=False)
        if best is None or cost < best[2]:
            best = (turned, T, cost)
    turned, T, cost = best
    pB_A = trimesh.transform_points(pB, T)
    d, _, _ = deviation_field(pB_A, mA)
    keep = np.abs(d) <= cover
    vertex_d, _, _ = deviation_field(trimesh.transform_points(mB.vertices, T), mA)
    hzA, hA = rA["hz_raw_points"], rA["hz_raw_values"]
    hzB = trimesh.transform_points(rB["hz_raw_points"], T)
    dist, idx = cKDTree(hzA).query(hzB, k=k_pair, distance_upper_bound=pair_radius)
    found = np.isfinite(dist)
    ok = found.any(axis=1)
    w = np.where(found, 1.0 / np.maximum(dist, 1e-6), 0.0)[ok]
    hA_at_B = (w * hA[np.where(found, idx, 0)[ok]]).sum(axis=1) / w.sum(axis=1)
    dh = rB["hz_raw_values"][ok] - hA_at_B
    fa, fb = rA["fit"], rB["fit"]
    dtheta = {p: fb["param_values"][fb["free_params"].index(p)]
              - fa["param_values"][fa["free_params"].index(p)] for p in PARAM_NAMES}
    facets, walls = _epoch_themes(rA, rB, T)
    # the rigid motion between the two design poses, half-turn taken out
    R = (FLIP_180 @ T if turned else T)[:3, :3]
    res = dict(
        first=first, second=second, turned=turned, icp_rms=float(np.sqrt(cost)),
        T=T, cover=cover, vertex_d=vertex_d,
        pose_angle_deg=float(np.degrees(Rotation.from_matrix(R).magnitude())),
        pose_shift_mm=float(np.linalg.norm(T[:3, 3])),
        points=pB_A[keep], d_change=d[keep], uncovered_frac=float(1 - keep.mean()),
        dh_points=hzB[ok], dh=dh, dtheta=dtheta,
        stats_change=deviation_stats(d[keep]), stats_dh=deviation_stats(dh),
        facets=facets, walls=walls,
    )
    with open(path, "wb") as f:
        pickle.dump(res, f)
    print(f"{title}: cached ({path})")
    EPOCHS[(first, second)] = res
    return res


#: A facet enters the epoch summaries only with at least this many points in
#: BOTH epochs. The 200k-point sample puts about 0.2 points per mm2 on the
#: surface, so 500 points is a facet of roughly 2500 mm2 (a 50 mm square):
#: on the slit tabs, extension edges and bolt rims below it the plane fit is
#: ill-conditioned and its normal moves by 5-50 deg between two captures of
#: an unchanged module (E01/E02, 2026-10-12), on the facets above it by
#: 0.2 deg rms.
EPOCH_FACET_MIN_POINTS = 500
#: A wall enters the epoch summaries only when its two-face model is
#: physical in BOTH epochs: |dt| at most h and the mid-surface tilt at most
#: this many degrees (the upper-left flank wall of E02/E03 has a one-sided
#: coverage that the model extrapolates into a thickness of -200 mm).
EPOCH_WALL_MAX_TILT_DEG = 10.0


def _epoch_flags(facets, walls):
    """Set the `ok` column of the epoch facet and wall tables in place from
    EPOCH_FACET_MIN_POINTS and EPOCH_WALL_MAX_TILT_DEG. Also applied to a
    cached result, so a changed threshold needs no recalculation."""
    facets["ok"] = facets["panel"] & (np.minimum(facets["n_A"], facets["n_B"])
                                      >= EPOCH_FACET_MIN_POINTS)
    walls["ok"] = ((np.maximum(walls["dt_A"].abs(), walls["dt_B"].abs()) <= BASE_KWARGS["h"])
                   & (np.maximum(walls["tilt_A"], walls["tilt_B"]) <= EPOCH_WALL_MAX_TILT_DEG))


def _facet_fits(points):
    """Per-facet plane fits of one point cloud in the design frame
    (nearest nominal facet, total least squares, Sec. 7): {facet: dict(n=
    point count, normal, phi=dip of the fitted normal in degrees, o=offset
    of the fitted plane from the nominal facet along its outward normal)}."""
    ids, _ = assign_points_to_facets(points, nominal_mesh, tri_face_id_nom)
    planes = fit_facet_planes(points, ids, faces_nom)
    placement = facet_placement_deviation(X_nom, faces_nom, planes, nominal_mesh,
                                          tri_face_id_nom)
    counts = np.bincount(ids, minlength=len(faces_nom))
    return {k: dict(n=int(counts[k]), normal=planes[k][1],
                    phi=float(np.degrees(np.arccos(np.clip(abs(planes[k][1][2]), 0, 1)))),
                    o=placement[k]["offset_mm"], tilt=placement[k]["tilt_deg"])
            for k in placement}


def _epoch_themes(rA, rB, T):
    """The three themes of Secs. 6-8 differenced between two scans of one
    specimen, the later scan's points mapped into the earlier scan's frame
    by T (so the difference of the two design poses drops out):

    - per FACET k (plane fits of Sec. 7 on the same nominal facet in both
      epochs): the signed change of the dip of the facet normal
      dphi = phi_B - phi_A (deg), the full angle between the two fitted
      normals angle_AB = arccos|n_A . n_B| (deg), and the change of the
      facet offset do = o_B - o_A (mm, positive = the facet moved outward);
    - per WALL w (the two-face model of Sec. 7, paired upper and lower
      faces): the thickness change ddt = dt_B - dt_A at the wall centroid
      (mm), next to it the same change from the normal-ray thickness of
      Sec. 6 averaged over the wall's facets (ddt_rays, n_rays points), and
      the change of the mid-surface offset ds = s_B - s_A (mm).
    Column `ok` marks the rows that enter the summaries (EPOCH_FACET_MIN_POINTS,
    EPOCH_WALL_MAX_TILT_DEG); every row is kept in the tables.
    Returns two DataFrames (facets, walls)."""
    ptsA = rA["pos_points"]
    ptsB = trimesh.transform_points(rB["pos_points"], T)
    h_local, is_panel, _, _ = facet_thickness_reference(X_nom, faces_nom, BASE_KWARGS["h"])
    cen = np.array([X_nom[list(f)].mean(axis=0) for f in faces_nom])

    fA, fB = _facet_fits(ptsA), _facet_fits(ptsB)
    rows = []
    for k in sorted(set(fA) & set(fB)):
        a, b = fA[k], fB[k]
        rows.append(dict(
            facet=k, panel=bool(is_panel[k]), x=cen[k, 0], y=cen[k, 1],
            n_A=a["n"], n_B=b["n"],
            ok=False,
            phi_A=a["phi"], phi_B=b["phi"], dphi=b["phi"] - a["phi"],
            angle_AB=float(np.degrees(np.arccos(np.clip(abs(a["normal"] @ b["normal"]), 0, 1)))),
            o_A=a["o"], o_B=b["o"], do=b["o"] - a["o"]))
    facets = pd.DataFrame(rows).set_index("facet")

    d_nomB, _, _ = deviation_field(ptsB, nominal_mesh)
    pairsB, _, _ = facet_pair_decomposition(
        ptsB, d_nomB, X_nom, faces_nom, nominal_mesh, tri_face_id_nom, BASE_KWARGS["h"])
    pairsA = rA["pairs"]
    # normal-ray thickness (Sec. 6) averaged over the wall's facets, per epoch
    tA_ids, _ = assign_points_to_facets(rA["thickness_points"], nominal_mesh, tri_face_id_nom)
    tB_pts = trimesh.transform_points(rB["thickness_points"], T)
    tB_ids, _ = assign_points_to_facets(tB_pts, nominal_mesh, tri_face_id_nom)
    rows = []
    for w in sorted(set(pairsA) & set(pairsB)):
        a, b = pairsA[w], pairsB[w]
        members = set(a["idx_lo"]) | set(a["idx_up"])
        mA = np.isin(tA_ids, list(members)); mB = np.isin(tB_ids, list(members))
        rA_t = rA["thickness_material_dev"][mA]; rB_t = rB["thickness_material_dev"][mB]
        rows.append(dict(
            wall=w, x=a["c_mid"][0], y=a["c_mid"][1],
            ok=False,
            dt_A=a["dt_mean"], dt_B=b["dt_mean"], ddt=b["dt_mean"] - a["dt_mean"],
            n_rays_A=int(mA.sum()), n_rays_B=int(mB.sum()),
            dt_rays_A=float(rA_t.mean()) if mA.any() else np.nan,
            dt_rays_B=float(rB_t.mean()) if mB.any() else np.nan,
            ddt_rays=(float(rB_t.mean() - rA_t.mean()) if mA.any() and mB.any() else np.nan),
            s_A=a["s_mean"], s_B=b["s_mean"], ds=b["s_mean"] - a["s_mean"],
            tilt_A=a["tilt_pos_deg"], tilt_B=b["tilt_pos_deg"]))
    walls = pd.DataFrame(rows).set_index("wall")
    _epoch_flags(facets, walls)   # the `ok` placeholders above
    return facets, walls


def epoch_theme_table(modules=None):
    """The per-facet and per-wall epoch changes of _epoch_themes summarised
    per specimen: mean, rms and the value of largest magnitude over the
    walls (ddt, and ddt_rays from the normal rays) and over the facets
    (dphi, angle_AB, do) whose `ok` flag is set; n_walls and n_facets count
    them as used/fitted. The per-facet and per-wall rows go to
    epoch_facets<set>.csv and epoch_walls<set>.csv, the summary to
    epoch_themes<set>.csv."""
    def _agg(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return dict(mean=float(v.mean()), rms=float(np.sqrt((v ** 2).mean())),
                    max=float(v[np.argmax(np.abs(v))]))
    rows, fac_all, wall_all = [], [], []
    for first, second in epoch_pairs(modules):
        e = EPOCHS.get((first, second)) or epoch_change(first, second)
        spec = SCAN_REGISTRY[first]["specimen"]
        f, w = e["facets"], e["walls"]
        fac_all.append(f.assign(specimen=spec)); wall_all.append(w.assign(specimen=spec))
        fo, wo = f[f["ok"]], w[w["ok"]]
        ddt, ddr, dphi, ang, do = (_agg(wo["ddt"]), _agg(wo["ddt_rays"]), _agg(fo["dphi"]),
                                   _agg(fo["angle_AB"]), _agg(fo["do"]))
        rows.append({
            "specimen": spec, "earlier": label(first), "later": label(second),
            "n_walls": f"{len(wo)}/{len(w)}",
            "ddt_mean": ddt["mean"], "ddt_rms": ddt["rms"], "ddt_max": ddt["max"],
            "ddt_rays_mean": ddr["mean"], "ddt_rays_rms": ddr["rms"],
            "n_facets": f"{len(fo)}/{len(f)}",
            "dphi_mean": dphi["mean"], "dphi_rms": dphi["rms"], "dphi_max": dphi["max"],
            "angle_AB_mean": ang["mean"], "angle_AB_max": ang["max"],
            "do_mean": do["mean"], "do_rms": do["rms"], "do_max": do["max"],
        })
    tag = set_tag(modules)
    pd.concat(fac_all).to_csv(os.path.join(OUT, f"epoch_facets{tag}.csv"))
    pd.concat(wall_all).to_csv(os.path.join(OUT, f"epoch_walls{tag}.csv"))
    df = pd.DataFrame(rows).set_index("specimen")
    df.to_csv(os.path.join(OUT, f"epoch_themes{tag}.csv"))
    return df


def epoch_change_table(modules=None, recalculate=False):
    """epoch_change for every specimen scanned twice in the set, one row
    per specimen. recalculate=False reads the cached results, True
    computes them again and overwrites the caches. Written to
    epoch_change<set>.csv."""
    rows = []
    for first, second in epoch_pairs(modules):
        e = epoch_change(first, second, recalculate=recalculate)
        sc, sh = e["stats_change"], e["stats_dh"]
        rows.append({
            "specimen": SCAN_REGISTRY[first]["specimen"],
            "earlier": label(first), "later": label(second),
            "turned_between": e["turned"], "scan_to_scan_icp_rms": e["icp_rms"],
            "pose_angle_deg": e["pose_angle_deg"], "pose_shift_mm": e["pose_shift_mm"],
            "uncovered_%": 100 * e["uncovered_frac"],
            "change_mean": sc["mean_signed"], "change_rms": sc["rms"],
            "change_p95": sc["p95_abs"],
            "dh_mean": sh["mean_signed"], "dh_rms": sh["rms"], "dh_p95": sh["p95_abs"],
            "dh_n": sh["n_points"],
            **{f"d_{p}": (np.degrees(v) if p == "gamma" else v)
               for p, v in e["dtheta"].items()},
        })
    df = pd.DataFrame(rows).set_index("specimen")
    df.to_csv(os.path.join(OUT, f"epoch_change{set_tag(modules)}.csv"))
    return df


_FACET_POLYS = {}


def facet_labels(points):
    """Name of the facet (I ... VII, formwork naming) whose upper face lies over
    each point in plan, "" off every facet (openings, slot, borders)."""
    if CACHE_TAG not in _FACET_POLYS:
        fw = _formwork()
        from shapely.affinity import scale
        from waterbomb.symmetric import module_page
        p = module_page.inputs({**module_page.presets().get("WB2.0", {}),
                                **{k: BASE_KWARGS[k] for k in PARAM_NAMES}})
        wb = module_page.model(p)["wb"]
        fw._outline(wb, "TMSEB")
        _FACET_POLYS[CACHE_TAG] = {
            f: [scale(fw._facet_top_polygon(wb, f, "TMSEB")[0], xfact=sx, yfact=sy, origin=(0, 0))
                for sx, sy in fw.QUARTERS.values()] for f in fw.FACETS}
    from shapely import contains_xy
    lab = np.full(len(points), "", object)
    for f, polys in _FACET_POLYS[CACHE_TAG].items():
        for poly in polys:
            lab[contains_xy(poly, points[:, 0], points[:, 1]) & (lab == "")] = f
    return lab


def dz_facets():
    """The facets the formwork casts dz thinner, {name: dz}."""
    return dict(cast_design().dz_map)
