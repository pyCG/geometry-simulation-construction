"""What the page draws, derived from the pipeline caches of a computed scan and stored next to them.

views/<set>/<scan>/ of the campaign's app folder holds, per module (<set> = kind + cache tag):
- summary.json  the numbers of the results table (alignment, the three reconstructions, the fitted parameters, the
                thickness h, the positioning field, bolt holes, computation times);
- heat.json     the top-view fields: the columns of the full-resolution thickness h (h_scan, h analytical) and a
                subsample of the positioning field d_pos;
- mesh.bin      the aligned scan mesh (the cached decimated one, vertices merged) with d_h and d_pos per vertex.
Each is rebuilt when a cache it comes from is newer. Cross-sections are cut on request from the aligned meshes,
remembered in memory, simplified as in scan_explorer (the same polylines and wall marks as the notebook page).
"""
from __future__ import annotations

import json
import os
import pickle
import struct
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import campaign as cp

LOCK = threading.RLock()          # scan_pipeline is configured globally: one user of it at a time
STEP_KEYS = ("pipeline", "aligned mesh", "positioning and h", "views")


def _sp():
    import scan_pipeline as sp
    return sp


def view_dir(sid, name=None):
    d = cp.app_dir(name) / "views" / cp.set_name() / sid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write(path, data):
    """A view file written in one step, under a name of this process and thread: a kill in the middle leaves no cut-short
    file that reads as fresh, and the kernel and the engine can write the same one at the same time."""
    path = Path(path)
    tmp = path.with_name("%s.%d.%d.tmp" % (path.name, os.getpid(), threading.get_ident()))
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    os.replace(tmp, path)


def _fresh(target, sources):
    return target.exists() and all(target.stat().st_mtime >= os.path.getmtime(s) for s in sources if os.path.exists(s))


def _num(v, nd=4):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


def _design_mesh():
    """The design the scans are drawn against: the cast module (scan_pipeline.CAST), else the plain module."""
    sp = _sp()
    cm = sp.cast_mesh() if hasattr(sp, "cast_mesh") else None
    return sp.nominal_mesh if cm is None else cm


def _load(sid):
    """Pipeline pickle, positioning fields and h arrays of a computed scan, against the reference of the pipeline:
    with CAST the h of the cast module (computed and stored once when missing) and d_pos less that of a perfect
    cast."""
    sp = _sp()
    f = sp.cache_files(sid)
    with open(f[0], "rb") as fh:
        r = pickle.load(fh)
    with open(f[2], "rb") as fh:
        pos = pickle.load(fh)
    hp, hv, ha = np.load(f[3]), np.load(f[4]), np.load(f[5])
    cm = sp.cast_mesh() if hasattr(sp, "cast_mesh") else None
    if cm is not None:
        cpath = os.path.join(sp.OUT, f"{sid}_h_cast{sp.CACHE_TAG}.npy")
        if os.path.exists(cpath) and os.path.getmtime(cpath) >= os.path.getmtime(f[4]):
            ha = np.load(cpath)
        else:
            ha = sp.h_analytical_field(hp, cm)
            with sp._atomic(cpath) as fh:
                np.save(fh, ha)
        tmp = dict(pos)
        d, ok = sp.dpos_field(tmp)
        pos = dict(pos, d_pos=d, d_pos_valid=ok)
    return r, pos, hp, hv, ha


# ------------------------------------------------------------------ summary

def timing(sid, name=None):
    p = view_dir(sid, name) / "timing.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def source_changed(sid, path, name=None):
    """True when the STL is no longer the file of the stored result, also when the new file keeps an older date. The
    first look at a result records the file it sees."""
    with LOCK:
        f = view_dir(sid, name) / "source.json"
        now = cp.stl_stamp(path)
        if not _fresh(f, [_sp().cache_files(sid)[0]]):
            _write(f, json.dumps(now))
            return False
        return json.loads(f.read_text(encoding="utf-8")) != now


def summary(sid, name=None):
    with LOCK:
        sp = _sp()
        out = view_dir(sid, name) / "summary.json"
        src = sp.cache_files(sid)
        if _fresh(out, src + [str(view_dir(sid, name) / "timing.json")]):
            return json.loads(out.read_text(encoding="utf-8"))
        r, pos, hp, hv, ha = _load(sid)
        ok = np.isfinite(ha)
        dh = hv[ok] - ha[ok]
        dp = pos["d_pos"][pos["d_pos_valid"]]
        fit = r["fit"]
        ref = sp.theta_reference() if hasattr(sp, "theta_reference") else {}
        par = {p: dict(value=_num(v), std=_num(s), nominal=_num(ref.get(p, sp.BASE_KWARGS[p])))
               for p, v, s in zip(fit["free_params"], fit["param_values"], fit["param_std"])}
        tm = timing(sid, name)
        steps = dict(tm.get("steps", {}))
        steps.setdefault("pipeline", r["timings"]["total_s"])
        res = dict(
            id=sid, label=sp.label(sid), kind=sp.KIND,
            icp_rms=_num(r["icp_rms"]), flip_180=bool(r.get("flip_180")), scale=_num((r.get("scale") or {}).get("scale")),
            triangles=int(r["scan_info"]["main_faces"]), debris=_num(r["scan_info"]["dropped_fraction"]),
            floor_removed=_num(r["floor_info"]["removed_frac"]),
            rms=dict(rigid=_num(r["stats_rigid"]["rms"]), m1=_num(r["stats_m1"]["rms"]), m2=_num(r["stats_m2"]["rms"]),
                     poisson=_num(r["cmp_poisson"]["rms"])),
            p95_rigid=_num(r["stats_rigid"]["p95_abs"]), hausdorff=_num(r["haus_rigid"]["hausdorff"]),
            fit=par, at_bound=list(fit.get("at_bound") or []),
            h=dict(scan_mean=_num(hv.mean()), scan_min=_num(hv.min()), scan_max=_num(hv.max()), n=int(len(hv)),
                   dh_mean=_num(dh.mean()) if len(dh) else None,
                   dh_p95=_num(np.percentile(dh, 95)) if len(dh) else None,
                   dh_min=_num(dh.min()) if len(dh) else None, dh_max=_num(dh.max()) if len(dh) else None),
            dpos=dict(mean=_num(dp.mean()), rms=_num(np.sqrt((dp ** 2).mean())), n=int(len(dp))),
            t_material=dict(mean=_num(r["stats_thickness_material"]["mean_signed_dev"]),
                            rms=_num(r["stats_thickness_material"]["rms_dev"])),
            orientation_rms=_num(r["stats_orientation"]["rms_deg"]),
            placement=dict(offset_rms=_num(r["stats_placement"]["rms_offset_mm"]),
                           tilt_mean=_num(r["stats_placement"]["mean_tilt_deg"]),
                           n=int(r["stats_placement"]["n_facets"])),
            bolts=dict(matched=int(r["stats_bolts"]["n_matched"]), candidates=int(r["stats_bolts"]["n_candidates"]),
                       mean=_num(r["stats_bolts"]["mean_distance_mm"])),
            steps={k: _num(v, 1) for k, v in steps.items()},
            t_total=_num(sum(v for v in steps.values() if v), 1),
            computed=time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(src[0]))),
        )
        _write(out, json.dumps(res))
        return res


# ------------------------------------------------------------------ top-view fields and the 3-D mesh

def _build(sid, name=None):
    """heat.json and mesh.bin of one scan."""
    import trimesh
    from scipy.spatial import cKDTree
    sp = _sp()
    d = view_dir(sid, name)
    r, pos, hp, hv, ha = _load(sid)
    dh = hv - ha
    # top view: every column of the thickness field, a subsample of the positioning field
    rng = np.random.default_rng(0)
    va = np.where(pos["d_pos_valid"])[0]
    sub = va[rng.choice(len(va), min(30_000, len(va)), replace=False)] if len(va) else va
    P, D = pos["pos_points"][sub], pos["d_pos"][sub]
    o = np.argsort(P[:, 2])
    heat = dict(hz=dict(x=np.round(hp[:, 0], 1).tolist(), y=np.round(hp[:, 1], 1).tolist(),
                        z=np.round(hp[:, 2], 1).tolist(), h=np.round(hv, 2).tolist(),
                        ha=[None if not np.isfinite(v) else round(float(v), 2) for v in ha]),
                dpos=dict(x=np.round(P[o, 0], 1).tolist(), y=np.round(P[o, 1], 1).tolist(),
                          d=np.round(D[o], 2).tolist()))
    _write(d / "heat.json", json.dumps(heat, separators=(",", ":")))
    # 3-D: the aligned mesh, vertices merged, the thickness deviation (inverse-distance mean of the 8 nearest
    # columns, none beyond 40 mm) and the positioning field (4 nearest samples, none beyond 6 mm) per vertex
    m = trimesh.load(sp.cache_files(sid)[1], process=False)
    m = trimesh.Trimesh(m.vertices, m.faces, process=True)
    V = np.asarray(m.vertices, dtype=float)
    fin = np.isfinite(dh)

    def idw(pts, vals, k, rmax):
        if len(pts) == 0:
            return np.full(len(V), np.nan)
        k = min(k, len(pts))
        dist, idx = cKDTree(pts).query(V, k=k)
        dist, idx = dist.reshape(len(V), k), idx.reshape(len(V), k)
        w = 1.0 / np.maximum(dist, 1e-6)
        out = (w * vals[idx]).sum(axis=1) / w.sum(axis=1)
        out[dist[:, 0] > rmax] = np.nan
        return out

    v_dh = idw(hp[fin], dh[fin], 8, 40.0)
    v_dp = idw(pos["pos_points"][va], pos["d_pos"][va], 4, 6.0)
    F = np.asarray(m.faces, dtype=np.uint32)
    _write(d / "mesh.bin", struct.pack("<II", len(V), len(F)) + V.astype("<f4").tobytes() + F.astype("<u4").tobytes()
           + v_dh.astype("<f4").tobytes() + v_dp.astype("<f4").tobytes())


def ensure(sid, name=None):
    """heat.json and mesh.bin up to date with the caches; returns the scan's view folder."""
    with LOCK:
        sp = _sp()
        d = view_dir(sid, name)
        src = sp.cache_files(sid)
        if not all(_fresh(d / f, src) for f in ("heat.json", "mesh.bin")):
            _build(sid, name)
        return d


# ------------------------------------------------------------------ the module and the cross-sections

def nominal():
    """The module of the comparison: its outline in plan, its bounds and its solid for the 3-D view."""
    with LOCK:
        sp = _sp()
        import scan_explorer as se
        m = sp.nominal_mesh
        return dict(plan=se._plan_edges(), bounds=np.round(m.bounds, 2).tolist(), kind=sp.KIND,
                    vertices=np.round(m.vertices, 3).ravel().tolist(), faces=np.asarray(m.faces).ravel().tolist())


# ------------------------------------------------------------------ cuts and their ladders

#: spacing of the stored cuts per direction (x, y, z) in mm: about one pixel of the slider
LADDER_STEP = (2.0, 2.0, 1.0)
LADDER_VERSION = 1
_KEYLOCKS, _KEYGUARD = {}, threading.Lock()


def _keylock(key):
    with _KEYGUARD:
        return _KEYLOCKS.setdefault(key, threading.Lock())


def _xc(segs, x0):
    """scan_plots._x_crossings vectorised: the heights where the section's segments cross x0, sorted."""
    if len(segs) == 0:
        return np.zeros(0)
    x1, z1, x2, z2 = segs[:, 0, 0], segs[:, 0, 1], segs[:, 1, 0], segs[:, 1, 1]
    ok = ((x1 - x0) * (x2 - x0) <= 0) & (np.abs(x2 - x1) > 1e-12)
    t = (x0 - x1[ok]) / (x2[ok] - x1[ok])
    return np.sort(z1[ok] + t * (z2[ok] - z1[ok]))


def wall_at(segs, x0):
    """scan_explorer._wall_at with the vectorised crossings, the same numbers 40 times faster: the thickness across
    the wall at x0 (vertical extent x cos of the trace slope over +-4 mm, scan_plots._across_wall) and the segment
    it is measured over (normal from the face slopes over +-6 mm, from the top face at a kink)."""
    import math
    zs = _xc(segs, x0)
    if len(zs) < 2:
        return None
    za, zb = _xc(segs, x0 - 4), _xc(segs, x0 + 4)
    slope4 = (zb[-1] - za[-1]) / 8.0 if len(za) and len(zb) else 0.0
    v = (zs[-1] - zs[0]) * math.cos(math.atan(abs(slope4)))
    if not np.isfinite(v):
        return None
    za, zb = _xc(segs, x0 - 6.0), _xc(segs, x0 + 6.0)
    if len(za) >= 2 and len(zb) >= 2:
        m_top, m_bot = (zb[-1] - za[-1]) / 12.0, (zb[0] - za[0]) / 12.0
        slope = (m_top if abs(math.degrees(math.atan(m_top) - math.atan(m_bot))) > 25 else 0.5 * (m_top + m_bot))
    else:
        slope = 0.0
    beta = math.atan(slope)
    ux, uz = -math.sin(beta), math.cos(beta)
    mx, mz = float(x0), 0.5 * (zs[0] + zs[-1])
    return (round(float(v), 2), round(mx - 0.5 * v * ux, 2), round(mz - 0.5 * v * uz, 2),
            round(mx + 0.5 * v * ux, 2), round(mz + 0.5 * v * uz, 2))


def cut(mesh, axis, station, marks):
    """One section: its polylines (chained and simplified as in scan_explorer) in the plane's own coordinates (the
    other horizontal axis and z, x and y for a plan cut) and the wall thickness at the marks."""
    import scan_explorer as se
    import trimesh
    n = np.zeros(3); n[axis] = 1.0
    o = np.zeros(3); o[axis] = station
    seg = trimesh.intersections.mesh_plane(mesh, plane_normal=n, plane_origin=o)
    if len(seg) == 0:
        segs = np.zeros((0, 2, 2))
    elif axis < 2:
        segs = np.stack([seg[:, :, 1 - axis], seg[:, :, 2]], axis=-1)
    else:
        segs = seg[:, :, :2]
    lines = []
    for L in se._chain(segs):
        S = se._rdp(L, se.EPS)
        if len(S) > 1:
            lines.append([round(float(v), 1) for v in S.ravel()])
    return dict(lines=lines, wall=[wall_at(segs, m) for m in marks] if axis < 2 else [])


def design_marks(axis):
    """Where the wall thickness is read, from the design alone so every comparison reads the same places: the
    section marks for y = const, a 100 mm ladder over the depth for x = const (scan_explorer._marks)."""
    import scan_explorer as se
    if axis == 2:
        return []
    b = _sp().nominal_mesh.bounds
    return [float(m) for m in se._marks(axis, float(b[0, 1 - axis]), float(b[1, 1 - axis]))]


def ladder(sid, axis, name=None):
    """The file of every cut of one scan (None: the design) along one direction, LADDER_STEP apart on a grid shared
    by all scans, so the page moves the cut without asking the server; computed once, rebuilt when the aligned mesh
    is newer."""
    import trimesh
    with LOCK:
        sp = _sp()
        path = view_dir(sid or "_design", name) / ("sections_%s_v%d.json" % ("xyz"[axis], LADDER_VERSION))
        src = [sp.cache_files(sid)[1]] if sid else []
        mesh = None if sid else _design_mesh()
        marks = design_marks(axis)
    with _keylock(str(path)):
        if _fresh(path, src):
            return path
        if mesh is None:
            mesh = trimesh.load(src[0], process=False)
        step = LADDER_STEP[axis]
        lo, hi = mesh.bounds[:, axis]
        k0, k1 = int(np.ceil((lo + 1.0) / step)), int(np.floor((hi - 1.0) / step))
        stations = [round(k * step, 3) for k in range(k0, k1 + 1)]
        cuts = [cut(mesh, axis, s, marks) for s in stations]
        data = dict(axis="xyz"[axis], step=step, k0=k0, stations=stations, marks=marks,
                    lines=[c["lines"] for c in cuts], wall=[c["wall"] for c in cuts])
        _write(path, json.dumps(data, separators=(",", ":")))
        return path


class Sections:
    """Cross-sections of the aligned scans and the analytical module, cut on request and remembered."""

    def __init__(self, keep_meshes=8, keep_cuts=6000):
        self.meshes, self.cuts = OrderedDict(), OrderedDict()
        self.keep_meshes, self.keep_cuts = keep_meshes, keep_cuts

    def clear(self):
        with LOCK:
            self.meshes.clear(); self.cuts.clear()

    def mesh(self, sid):
        import trimesh
        sp = _sp()
        if sid is None:
            return _design_mesh()
        f = sp.cache_files(sid)[1]
        stamp = os.path.getmtime(f)
        if sid not in self.meshes or self.meshes[sid][0] != stamp:   # calculated again: the new mesh and its cuts
            self.meshes[sid] = (stamp, trimesh.load(f, process=False))
            self.cuts = OrderedDict((k, v) for k, v in self.cuts.items() if k[0] != sid)
            while len(self.meshes) > self.keep_meshes:
                self.meshes.popitem(last=False)
        self.meshes.move_to_end(sid)
        return self.meshes[sid][1]

    def meta(self, sids):
        """Per cut direction: the station range on the ladder grid, the fixed window of the section (all the
        compared scans fit) and the marks of design_marks."""
        with LOCK:
            b = np.vstack([self.mesh(None).bounds] + [self.mesh(s).bounds for s in sids])
            lo, hi = b[0::2].min(axis=0), b[1::2].max(axis=0)
            res = {}
            for axis, key in enumerate("xyz"):
                if axis < 2:
                    other = 1 - axis
                    lim = [lo[other] - 10, hi[other] + 10, lo[2] - 5, hi[2] + 5]
                else:
                    lim = [lo[0] - 10, hi[0] + 10, lo[1] - 10, hi[1] + 10]
                st = LADDER_STEP[axis]
                res[key] = dict(lo=float(np.ceil((lo[axis] + 1.0) / st) * st), hi=float(np.floor((hi[axis] - 1.0) / st) * st),
                                step=st, lim=[round(float(v), 1) for v in lim], marks=design_marks(axis))
            return res

    def _cut(self, sid, axis, station, marks):
        mesh = self.mesh(sid)
        key = (sid, axis, round(station, 1), tuple(marks))
        if key in self.cuts:
            self.cuts.move_to_end(key)
            return self.cuts[key]
        res = cut(mesh, axis, station, marks)
        self.cuts[key] = res
        while len(self.cuts) > self.keep_cuts:
            self.cuts.popitem(last=False)
        return res

    def section(self, sids, axis, station, marks):
        with LOCK:
            return dict(axis="xyz"[axis], station=station, nominal=self._cut(None, axis, station, marks),
                        scans={s: self._cut(s, axis, station, marks) for s in sids})


def coolwarm(n=256):
    import matplotlib
    cm = matplotlib.colormaps["coolwarm"]
    return [matplotlib.colors.to_hex(cm(i / (n - 1))) for i in range(n)]
