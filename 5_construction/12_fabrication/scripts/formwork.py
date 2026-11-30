"""
Casting formwork of the WB modules (TMSEB of WB 2.0, TMS of WB 1.0): two moulds, side parts and slit parts.

TM.py extrudes the zero-thickness facets vertically by h, and the slit of TMS.py is cut by the interface
facet of the diagonal neighbour, a vertical extrusion by h as well.  The slot is the region between the two
interface planes of the neighbour, n . x = d_lo and n . x = d_hi with d_hi - d_lo = h |n_z|, behind the end
face y = y_e of the slit, so it is h deep along z, as deep as the plate it cuts.  Every vertical line through
the module meets the concrete in one interval [z_lo, z_hi] (z_intervals checks it): the module has no undercut
along z, and the moulds part along z.

    lower mould    its contact face, the lower face of the module and of the side parts, extruded down by
                   h_formwork along z, with walls where a step of the contact face higher than h_formwork meets the
                   concrete, flanges t_flange thick at the segment cuts within the outline down to the base plane,
                   legs t_flange wide along x = +-X down to it, and the places for the holes left open
    upper mould    the same over the upper face, its flanges up to the top plane z_top, with the layer of the
                   tolerance dz on its contact face and the two clamp bars of every slit part on its back over VI
    end of the slot  beside the end of the slot (the wedge of the extended facets and the notch past it) the
                   shells do not follow the faces: the molds meet on the plane of the wedge carried on to the slit
                   part, their backs carry on the backs of the plates of IV and VI, and the plate of VI is carried
                   on to the slit part on its other side (_wedge_zone, as formwork_v3.3dm)
    side parts     strips w_f wide around the outline between the two moulds: the outline profile of the module
                   continued outward, so they set the thickness at the edge.  M5 bolts normal to the face of the
                   strip go from the back of the upper shell through the side part into Ruthex inserts in the lower
                   shell
    slit parts     one per quarter: the plate in the slot, t_slit thick, crossing the lower mould, the cavity and
                   the upper mould, held by two M5 bolts through the two clamp bars of the upper mould (as
                   formwork_v3.3dm).  Along z it would lock (over one half of the slot the concrete lies below it,
                   over the other half above it), so it slides out in its own plane, along the end face of the slit,
                   30 deg off z

Every M5 bolt goes into a Ruthex insert RX-M5Sx5.8, but for the flange bolts across the mirror cuts x = 0 and y = 0,
which go through both flanges into a nut: the formwork is the same in every quarter (the UR quarter mirrored), as the
half y > 0, printed again mirrored, is, and a bolt into an insert across a mirror plane would find an insert on both
sides.  The flanges are bolted horizontally across the cuts.  Removal:
the placeholders out along their axes, the clamp bolts, the slit parts along their planes, then along z the upper
mould, the side parts, and the cast module off the lower mould (demould_check).  The derivation is Section 3 of
90_Papers/06_JP_ManExp.

    FormworkDesign  the main inputs (defaults those of formwork_v3.3dm), every other length follows (derived)
    module_solid    the cast module: the module of the catalogue at its stage, the slit parts and the bolt openings
                    of the placeholders taken out, and the tolerance dz on the facets chosen
    build           every part of the formwork of a module (Formwork)

Module frame of the catalogue (origin at the centre, z up), all lengths in mm.  The geometry is built with the
manifold3d Boolean engine; trimesh holds the meshes for checks and export.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import manifold3d as m3

from waterbomb.symmetric import holes
from waterbomb.symmetric.mapping import newell_normal

FACETS = ("I", "II", "III", "IV", "V", "VI", "VII")
QUARTERS = {"UR": (1, 1), "UL": (-1, 1), "LR": (1, -1), "LL": (-1, -1)}
RHO_PLA = 1.24e-3        # g/mm3
BOLT_LENGTHS = (10, 12, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140,
                150, 160, 180, 200)   # ISO 4762 / ISO 4017 stock lengths

COLOUR = dict(lower=(0.55, 0.60, 0.67), upper=(0.00, 0.33, 0.62), side=(0.84, 0.37, 0.00),
              slit=(0.80, 0.03, 0.12), concrete=(0.80, 0.80, 0.78), bolt=(0.25, 0.25, 0.25))


# ── the main inputs ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FormworkDesign:
    """Main inputs of the formwork, the defaults those of the hand-made formwork_v3.3dm of WB 2.0.

    The cast module is the module of the catalogue at the stage cast (TMSEB for WB 2.0, TMS for WB 1.0) with the
    fabrication tolerances: dz = ((facet, mm), ...) lowers the upper formwork over the facets given (3 mm on III,
    VI and VII); the slit part, t_slit thick, forms the slot, which so is wider than the plate of the neighbour on
    the side of its lower wall, and starts c_e before the end of the slot; the bolt openings are formed by M18
    bolts as cast-in placeholders, d_open = 18.  Each mould is its contact face extruded by h_formwork along z, cut
    into segments at x = 0, y = 0, x = +-cuts_x and y = +-cuts_y (None: as few cuts as make every segment fit the
    bed, each c_cut off the slit part and the placeholders; WB 2.0 y = 182.75 as the 3dm), with flanges t_flange
    thick at the cuts within the outline, down to the base plane (the lowest point of the lower mould) and up to
    the top plane z_top over the upper mould, and with legs t_flange wide along the ends x = +-X of the lower mould
    down to the base plane.  The side parts are w_f wide; the M5 bolts are at most s_b apart and sit in Ruthex
    inserts (insert: bore, length, outer diameter, least wall).  The slit part reaches e_slit (along z) below the
    lower plane of facet VI; the clamp bars stand h_bar high (normal to facet VI) on the back of the upper mould
    over VI, their outer faces normal to it and at most t_bar (along the normal of the plate) off the slit part,
    l_bar long along y from y_bar (upper bar, lower bar) past the start of the slit part, and hold it with two
    bolts at y_clamp past that start.  bed is the build volume of the printer (Bambu Lab H2D)."""
    dz: tuple = (("III", 3.0), ("VI", 3.0), ("VII", 3.0))
    cast: str = "TMSEB"
    t_slit: float = 10.2
    c_e: float = 2.0
    d_open: float = 18.0
    h_formwork: float = 15.0
    w_f: float = 15.0
    t_flange: float = 20.0
    cuts_x: tuple = None
    cuts_y: tuple = (182.75,)
    c_cut: float = 5.0
    z_top: float = 124.3
    d_bolt: float = 5.0
    s_b: float = 100.0
    insert: tuple = (6.4, 5.8, 7.1, 2.6)
    e_slit: float = 32.0
    t_bar: float = 16.7
    h_bar: float = 12.5
    l_bar: float = 114.1
    y_bar: tuple = (52.4, 49.6)
    y_clamp: tuple = (84.7, 146.4)
    bed: tuple = (325.0, 320.0, 325.0)

    @property
    def dz_map(self):
        return {k: float(v) for k, v in self.dz}


def derived(design, wb=None):
    """Every length of the formwork that follows from the main inputs, by the rules below."""
    d = design.d_bolt
    d_i, l_i, D_i, w_i = design.insert
    return dict(
        t_w=design.h_formwork,          # wall along a cliff of the contact face, as thick as the shell
        d_hole=d + 0.3,                 # clearance hole of the M5 bolts (5.3 as the 3dm)
        d_cb=2 * d + 1.0,               # head and washer
        d_open=design.d_open,           # bolt opening, formed by an M18 placeholder
        d_guide=design.d_open + 0.4,    # hole of a placeholder through the shells (18.4 as the 3dm)
        r_s=d + 1.5,                    # seat of a head (d_cb / 2 + 1)
        d_ins=d_i, l_ins=l_i + 1.0,     # bore of a Ruthex insert and its depth (insert length + 1)
        r_ins=D_i / 2 + w_i,            # material around an insert: outer radius + least wall
        a_p=45.0,                       # flattest face printed without support, from the bed
        step=1.0,                       # raster of the height maps
    )


# ── manifold helpers ─────────────────────────────────────────────────────────

def _m(V, F):
    return m3.Manifold(m3.Mesh64(vert_properties=np.ascontiguousarray(V, dtype=np.float64),
                                 tri_verts=np.ascontiguousarray(F, dtype=np.uint64)))


def to_trimesh(M):
    import trimesh
    mesh = M.to_mesh64()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3].copy(), np.asarray(mesh.tri_verts).copy(),
                           process=False)


def from_trimesh(t):
    return _m(t.vertices, t.faces)


def _hull(P):
    return m3.Manifold.hull_points(np.asarray(P, dtype=np.float64))


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return m3.Manifold.cube(hi - lo).translate(lo)


def _union(ms):
    ms = [m for m in ms if m is not None and not m.is_empty()]
    if not ms:
        return m3.Manifold()
    return ms[0] if len(ms) == 1 else m3.Manifold.batch_boolean(ms, m3.OpType.Add)


def _minus(a, ms):
    ms = [m for m in (ms if isinstance(ms, (list, tuple)) else [ms]) if m is not None and not m.is_empty()]
    if a.is_empty() or not ms:
        return a
    return m3.Manifold.batch_boolean([a] + ms, m3.OpType.Subtract)


def _rings(poly):
    from shapely.geometry import Polygon, MultiPolygon
    polys = [poly] if isinstance(poly, Polygon) else list(getattr(poly, "geoms", []))
    out = []
    for p in polys:
        if p.is_empty:
            continue
        out.append(np.asarray(p.exterior.coords, float)[:-1])
        out += [np.asarray(r.coords, float)[:-1] for r in p.interiors]
    return out


def _prism(poly, z0, z1):
    """Vertical prism of a shapely (multi)polygon between z0 and z1."""
    rings = _rings(poly)
    if not rings:
        return m3.Manifold()
    cs = m3.CrossSection(rings, m3.FillRule.EvenOdd)
    return m3.Manifold.extrude(cs, z1 - z0).translate([0.0, 0.0, z0])


def _frame(d):
    d = np.asarray(d, float) / np.linalg.norm(d)
    a = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, d)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u), d


def _cylinder(p0, p1, r, n=48):
    """Cylinder of radius r on the segment p0 -> p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    u, v, d = _frame(p1 - p0)
    T = np.c_[u, v, d, p0]
    return m3.Manifold.cylinder(L, r, r, n).transform(T)


def _mirror(M, sx, sy):
    if sx > 0 and sy > 0:
        return M
    return M.transform(np.c_[np.diag([float(sx), float(sy), 1.0]), np.zeros(3)])


def _flip_z(M):
    return M.transform(np.c_[np.diag([1.0, 1.0, -1.0]), np.zeros(3)])


def _halfspace(M, n, d):
    """The part of M where n . x >= d."""
    n = np.asarray(n, float)
    k = float(np.linalg.norm(n))
    return M.trim_by_plane(n / k, d / k)


def _clean(M, min_volume=1.0):
    """M without the components of less than min_volume mm3, the sheets a Boolean leaves on coincident faces."""
    if M.is_empty():
        return M
    comps = M.decompose()
    if len(comps) == 1:
        return M
    keep = [c for c in comps if c.volume() > min_volume]
    return m3.Manifold.compose(keep) if keep else m3.Manifold()


def volume(M):
    return 0.0 if M.is_empty() else float(M.volume())


# ── planes of the module ─────────────────────────────────────────────────────

def facet_planes(wb):
    """[(n, d, facet, side, quarter)] of the lower and upper plane of every facet in every quarter of the
    module, n with n_z > 0 (n . x = d), the upper plane h higher along z."""
    X = wb.X_ur_ZTM
    out = []
    for name, f in zip(FACETS, wb.I_ur_SURFACES_ZTM):
        n = newell_normal(X[f])
        n = n / np.linalg.norm(n)
        n = n if n[2] > 0 else -n
        d = float(n @ X[f][0])
        for q, (sx, sy) in QUARTERS.items():
            s = np.array([sx, sy, 1.0])
            out.append((n * s, d, name, "lower", q))
            out.append((n * s, d + wb.h * n[2], name, "upper", q))
    return out


def _outline_stage(stage):
    """The stage whose node array holds the outline: TMSEB has the outline of TMSE."""
    return "TMSE" if stage == "TMSEB" else stage


def neighbour_planes(wb):
    """(n, d_lo, d_hi, y_e) of the slot of the UR quarter: the two interface planes of the diagonal neighbour,
    n . x = d_lo and n . x = d_hi (n with n_z > 0, d_hi - d_lo = h n_z), and the end y = y_e of the slit."""
    wb._catalogue_ensure("TMS")
    Xs = wb.X_slit_j + wb.e_x_y_vector
    ds = []
    for tri in (Xs[[0, 1, 2]], Xs[[3, 4, 5]]):
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        n = n / np.linalg.norm(n)
        n = n if n[2] > 0 else -n
        ds.append((n, float(n @ tri[0])))
    n = ds[0][0]
    d = sorted([ds[0][1], float(n @ (Xs[3]))])
    return n, d[0], d[1], float(wb.X_slit[:, 1].min())


# ── the cast module ──────────────────────────────────────────────────────────

def stage_solid(wb, stage="TMSEB", openings=True):
    """The module of the catalogue at a stage as a closed manifold: for TMSEB holes.solid, the planar faces and the
    walls of the bolt openings of diameter d_b (with openings=False the same faces closed), for TMSE and TMS the
    planar faces."""
    wb._catalogue_ensure(stage)
    if stage == "TMSEB" and openings:
        X, faces, walls = holes.solid(wb, "TMSEB", "E")
    else:
        X, I = wb.catalogue_surfaces(stage, "E")
        X = np.asarray(X, float)
        faces, walls = holes.planar_faces(X, I), []
    X, tris = holes.triangles(X, faces, walls)
    return _m(X, np.asarray(tris))


def tmseb_solid(wb, openings=True):
    return stage_solid(wb, "TMSEB", openings)


def _outline(wb, stage="TMSEB"):
    """Half extents (X, Y) of the module outline and the z range of the module.  The end faces of the TMSE at
    y = Y lie up to 0.01 mm apart (the extension takes them from the neighbour), so X and Y are the innermost
    end face, where module_solid trims the module to a plane (the largest x and y without such faces)."""
    st = _outline_stage(stage)
    wb._catalogue_ensure(st)
    X = getattr(wb, "X_ur_" + st)
    ex, ey = [], []
    for f in getattr(wb, "I_ur_SURFACES_" + st):
        P = X[list(f)]
        n = newell_normal(P)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        if abs(n[0]) > 0.999 and P[:, 0].min() > X[:, 0].max() - 1.0:
            ex.append(P[:, 0].min())
        if abs(n[1]) > 0.999 and P[:, 1].min() > X[:, 1].max() - 1.0:
            ey.append(P[:, 1].min())
    return (float(min(ex)) if ex else float(X[:, 0].max()), float(min(ey)) if ey else float(X[:, 1].max()),
            float(X[:, 2].min()), float(X[:, 2].max()))


def _facet_top_polygon(wb, name, stage="TMSEB"):
    """Plan polygon of the upper faces of a facet in the UR quarter of the module at a stage."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    k = FACETS.index(name)
    X0 = wb.X_ur_ZTM
    n = newell_normal(X0[wb.I_ur_SURFACES_ZTM[k]])
    n = n / np.linalg.norm(n)
    n = n if n[2] > 0 else -n
    d_up = float(n @ X0[wb.I_ur_SURFACES_ZTM[k]][0]) + wb.h * n[2]
    st = _outline_stage(stage)
    X = getattr(wb, "X_ur_" + st)
    polys = []
    for f in getattr(wb, "I_ur_SURFACES_" + st):
        P = X[list(f)]
        m = newell_normal(P)
        if np.linalg.norm(m) < 1e-9:
            continue
        m = m / np.linalg.norm(m)
        if abs(abs(m @ n) - 1) < 1e-6 and np.all(np.abs(P @ n - d_up) < 1e-4):
            polys.append(Polygon(P[:, :2]).buffer(0))
    return unary_union(polys), n, d_up


def module_solid(wb, design, openings=True, tolerances=True):
    """The cast module as a manifold: the module of the catalogue at the stage design.cast (stage_solid, without
    its own openings), trimmed to the outline planes x = +-X, y = +-Y (the end faces of the TMSE lie up to
    0.01 mm apart), with the tolerances (tolerances=True): the upper face of every facet in dz lowered by dz (a
    vertical step at its border) and the slit part of every quarter (slit_solid, t_slit thick, so c_s thicker than the plate of the
    neighbour and c_e longer) taken out, and with openings the bolt openings of diameter d_open along the bolt
    axes of the TMSEB, formed by the placeholders."""
    from shapely.affinity import scale
    from shapely.geometry import box as sbox
    M = stage_solid(wb, design.cast, False)
    Xo, Yo, z_min, z_max = _outline(wb, design.cast)
    big = 1000.0
    cut = []
    if tolerances:
        for name, dz in design.dz_map.items():
            if dz <= 0:
                continue
            poly, n, d_up = _facet_top_polygon(wb, name, design.cast)
            inside = sbox(-big, -big, Xo, Yo)               # past the outer outline only, never over x = 0
            poly = poly.union(poly.buffer(5.0, join_style=2).difference(inside))    # or y = 0 into the next quarter
            for sx, sy in QUARTERS.values():
                P = _prism(scale(poly, xfact=sx, yfact=sy, origin=(0, 0)), -big, big)
                cut.append(_halfspace(P, n * np.array([sx, sy, 1.0]), d_up - dz * n[2]))
        S = slab(wb, design)
        if S["c_s"] > 0 or design.c_e > 0:
            cut += [_mirror(slit_solid(wb, design, S), sx, sy) for sx, sy in QUARTERS.values()]
    if openings and design.cast == "TMSEB":
        for p0, p1 in holes.hole_axes(wb, "E"):
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            cut.append(_cylinder(p0 - 5.0 * d, p1 + 5.0 * d, design.d_open / 2.0, 48))
    return _minus(M, cut) ^ _box([-Xo, -Yo, z_min - 10.0], [Xo, Yo, z_max + 10.0])


def dz_layer(wb, design):
    """The layer of the tolerance, part of the upper mould: over every facet in dz, the band between its upper
    plane n . x = d_up and the plane dz (along z) lower, n . x = d_up - dz n_z, over the plan of its upper face,
    within the outline.  The upper mould lies on the nominal module with its back h_formwork over it, and this
    layer on its contact face sets the cast dz thinner there."""
    from shapely.affinity import scale
    from shapely.geometry import box as sbox
    Xo, Yo, z_min, z_max = _outline(wb, design.cast)
    out = []
    for name, dz in design.dz_map.items():
        if dz <= 0:
            continue
        poly, n, d_up = _facet_top_polygon(wb, name, design.cast)
        poly = poly.intersection(sbox(0.0, 0.0, Xo, Yo))
        if poly.is_empty or poly.area < 1.0:
            continue
        for sx, sy in QUARTERS.values():
            P = _prism(scale(poly, xfact=sx, yfact=sy, origin=(0, 0)), z_min - 10.0, z_max + 10.0)
            m = n * np.array([sx, sy, 1.0])
            out.append(_halfspace(_halfspace(P, m, d_up - dz * n[2]), -m, -(d_up + 0.1 * n[2])))   # 0.1 into the shell
    return _union(out)


def facet_plane(wb, name, side, quarter="UR"):
    """(n, d) of the lower or upper plane of a facet in a quarter, n . x = d with n_z > 0."""
    for n, d, f, s_, q in facet_planes(wb):
        if f == name and s_ == side and q == quarter:
            return n, d
    raise ValueError(f"no facet {name}")


def slit_solid(wb, design, S=None):
    """The slit part of the UR quarter as in formwork_v3.3dm, before its holes: the plate between the lower wall of
    the slot moved by c_s and its upper wall, n . x in [d_lo, d_hi] (t_slit thick), from the end face of the slot moved back by
    c_e (m_e . x >= d_e - c_e) to the outer face y = Y + w_f, and between two planes parallel to facet VI,
    n6 . x in [d6_lo - e_slit n6_z, d6_up + h_formwork n6_z + h_bar]: from e_slit (along z) under the lower
    plane of VI to the top of the clamp bars."""
    S = S or slab(wb, design)
    Xo, Yo, z_min, z_max = _outline(wb, design.cast)
    n6, d6_lo = facet_plane(wb, "VI", "lower")
    _, d6_up = facet_plane(wb, "VI", "upper")
    a6 = d6_lo - design.e_slit * n6[2]
    b6 = d6_up + design.h_formwork * n6[2] + design.h_bar
    B = _box([-10.0, S["y_e"] - 100.0, z_min - 300.0], [Xo + 300.0, Yo + design.w_f, z_max + 300.0])
    B = _halfspace(B, S["m_e"], S["d_e"] - design.c_e)
    B = _halfspace(_halfspace(B, S["n"], S["d_lo"]), -S["n"], -S["d_hi"])
    return _halfspace(_halfspace(B, n6, a6), -n6, -b6)


# ── height maps ──────────────────────────────────────────────────────────────

def heights(mesh, xs, ys):
    """z_lo, z_hi (nan where no face lies over the point) and the triangles that give them, on the grid
    xs x ys (arrays of shape (len(ys), len(xs))), from every non-vertical triangle of the mesh."""
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int)
    ny, nx = len(ys), len(xs)
    lo = np.full((ny, nx), np.inf)
    hi = np.full((ny, nx), -np.inf)
    f_lo = np.full((ny, nx), -1)
    f_hi = np.full((ny, nx), -1)
    x0, dx, y0, dy = xs[0], xs[1] - xs[0], ys[0], ys[1] - ys[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        _heights_loop(V, F, xs, ys, x0, dx, y0, dy, lo, hi, f_lo, f_hi)
    lo[~np.isfinite(lo)] = np.nan
    hi[~np.isfinite(hi)] = np.nan
    return lo, hi, f_lo, f_hi


def _heights_loop(V, F, xs, ys, x0, dx, y0, dy, lo, hi, f_lo, f_hi):
    ny, nx = lo.shape
    for k, (a, b, c) in enumerate(F):
        A, B, C = V[a], V[b], V[c]
        det = (B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1])
        if abs(det) < 1e-12:
            continue
        i0 = max(0, int(math.ceil((min(A[0], B[0], C[0]) - x0) / dx - 1e-9)))
        i1 = min(nx - 1, int(math.floor((max(A[0], B[0], C[0]) - x0) / dx + 1e-9)))
        j0 = max(0, int(math.ceil((min(A[1], B[1], C[1]) - y0) / dy - 1e-9)))
        j1 = min(ny - 1, int(math.floor((max(A[1], B[1], C[1]) - y0) / dy + 1e-9)))
        if i1 < i0 or j1 < j0:
            continue
        gx, gy = np.meshgrid(xs[i0:i1 + 1], ys[j0:j1 + 1])
        l1 = ((B[1] - C[1]) * (gx - C[0]) + (C[0] - B[0]) * (gy - C[1])) / ((B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1]))
        l2 = ((C[1] - A[1]) * (gx - C[0]) + (A[0] - C[0]) * (gy - C[1])) / ((B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1]))
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if not inside.any():
            continue
        z = l1 * A[2] + l2 * B[2] + l3 * C[2]
        sub_lo, sub_hi = lo[j0:j1 + 1, i0:i1 + 1], hi[j0:j1 + 1, i0:i1 + 1]
        fl, fh = f_lo[j0:j1 + 1, i0:i1 + 1], f_hi[j0:j1 + 1, i0:i1 + 1]
        m = inside & (z < sub_lo)
        sub_lo[m], fl[m] = z[m], k
        m = inside & (z > sub_hi)
        sub_hi[m], fh[m] = z[m], k


def z_intervals(mesh, step=2.5):
    """Largest number of separate intervals in which a vertical line meets the solid, over a grid of lines
    across its plan (1 = no undercut along z), and the number of lines that pass through without a hit."""
    lo, hi = mesh.bounds
    xs = np.arange(lo[0] + step / 2, hi[0], step)
    ys = np.arange(lo[1] + step / 2, hi[1], step)
    G = np.array([(x, y) for y in ys for x in xs])
    O = np.c_[G, np.full(len(G), lo[2] - 10.0)]
    D = np.tile([0.0, 0.0, 1.0], (len(G), 1))
    _, ri, _ = mesh.ray.intersects_location(O, D, multiple_hits=True)
    hits = np.bincount(ri, minlength=len(G))
    return int(hits.max() // 2), int((hits == 0).sum()), len(G)


# ── plan layout ──────────────────────────────────────────────────────────────

def _plane_z(p, x, y):
    return p[0] + p[1] * np.asarray(x) + p[2] * np.asarray(y)


def _above(M, p):
    """The part of M above the plane z = a + b x + c y."""
    return _halfspace(M, [-p[1], -p[2], 1.0], p[0])


def _mirror_plane(p, sx, sy):
    return (p[0], p[1] * sx, p[2] * sy)


def _flip_plane(p):
    return (-p[0], -p[1], -p[2])


def _mirror_polygon(poly, sx, sy):
    from shapely.affinity import scale
    return scale(poly, xfact=sx, yfact=sy, origin=(0, 0))


def _classify(mesh, wb, design):
    """Per triangle of the module: the facet whose (lower or upper, dz-lowered) plane holds it, or None for the
    slot walls, the wedge at the notch and the vertical faces."""
    planes = facet_planes(wb)
    dzm = design.dz_map
    extra = [(n, d - dzm[f] * n[2], f, "upper", q) for n, d, f, s, q in planes if s == "upper" and dzm.get(f, 0) > 0]
    planes = planes + extra
    N = np.asarray(mesh.face_normals, float)
    C = np.asarray(mesh.triangles_center, float)
    out = []
    for n, c in zip(N, C):
        if abs(n[2]) < 1e-6:
            out.append(None)
            continue
        n = n if n[2] > 0 else -n
        hit = None
        for m, d, f, s, q in planes:
            if abs(n @ m - 1) < 1e-6 and abs(m @ c - d) < 1e-3:
                hit = (f, s)
                break
        out.append(hit)
    return out


def slab(wb, design):
    """The plate of the slit part in the UR quarter: the plate of the neighbour in the slot, as the TMSEB has it.
    n (unit, n_z > 0), the planes n . x = d_lo (the lower face of the slit part, t_slit under the upper wall, so the
    lower wall d_lo0 of the slot moved by c_s = t_slit - h n_z) and n . x = d_hi (the upper wall), the end y = y_e of the slit, the end face of the
    slot m_e . x = d_e through the three points of the slit at its end (m_e = e_y for WB 2.0, turned for other
    modules), and the direction t the slit part comes out in, the line of the end face in the plate, rising
    (t . n = t . m_e = 0)."""
    n, d_lo, d_hi, y_e = neighbour_planes(wb)
    Xs = np.asarray(wb.X_slit, float)                      # the three points of the slit at its end span the face
    P = Xs[np.argsort(Xs[:, 1])[:3]]
    m_e = np.cross(P[1] - P[0], P[2] - P[0])
    m_e = m_e / np.linalg.norm(m_e)
    m_e = m_e if m_e[1] > 0 else -m_e
    d_e = float(m_e @ P[0])
    t = np.cross(n, m_e)
    t = t / np.linalg.norm(t)
    t = t if t[2] > 0 else -t
    c_s = max(design.t_slit - (d_hi - d_lo), 0.0)             # the slot wider than the plate of the neighbour
    return dict(n=n, d_lo=d_hi - max(design.t_slit, d_hi - d_lo), d_lo0=d_lo, d_hi=d_hi, y_e=y_e, t=t, m_e=m_e,
                d_e=d_e, c_s=c_s)


def outer_faces(mesh, cover, box):
    """The outer end faces of the module: its vertical faces, grouped by plane, whose ray along the outward normal
    leaves the box of the formwork without crossing the plan of the module again (so not the end faces into the
    notch, nor the steps of the tolerance dz).  [dict(m, u, c, poly, seg, zs)]: m the outward normal, u = e_z x m,
    the plane m . p = c, poly the face in (s, z) with s = u . p, seg its two ends in plan, zs its z range there."""
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union
    x0, y0, x1, y1 = box
    groups = []
    for T, n in zip(mesh.triangles, mesh.face_normals):
        if abs(n[2]) > 0.05 or math.hypot(n[0], n[1]) < 0.5:      # vertical, or nearly (the catalogue outline of
            continue                                              # WB 1.0 has an end face 2 deg off)
        m = np.array([n[0], n[1], 0.0]) / math.hypot(n[0], n[1])
        c = float(m @ T.mean(axis=0))
        for g in groups:
            if g["m"] @ m > 1 - 1e-6 and abs(g["c"] - c) < 0.01:
                g["tris"].append(T)
                break
        else:
            groups.append(dict(m=m, c=c, tris=[T]))
    reach = 2.0 * (abs(x0) + abs(x1) + abs(y0) + abs(y1))
    inner = cover.buffer(-0.05)
    out = []
    for g in groups:
        m, c = g["m"], g["c"]
        u = np.array([-m[1], m[0], 0.0])
        Q = [np.c_[T @ u, T[:, 2]] for T in g["tris"]]
        poly = unary_union([Polygon(P).buffer(0) for P in Q
                            if abs((P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[2, 0] - P[0, 0]) * (P[1, 1] - P[0, 1])) > 1e-6])
        if poly.is_empty or poly.area < 1.0:
            continue
        poly = poly.buffer(0.01, join_style=2).buffer(-0.01, join_style=2)
        for part in getattr(poly, "geoms", [poly]):           # each piece of the plane its own face, with its ends
            if part.area < 1.0:
                continue
            s0, _, s1, _ = part.bounds
            p = u[:2] * 0.5 * (s0 + s1) + m[:2] * c
            if LineString([p + 0.5 * m[:2], p + reach * m[:2]]).intersects(inner):
                continue
            seg = (u[:2] * s0 + m[:2] * c, u[:2] * s1 + m[:2] * c)
            zs = (_profile_extent(part, s0 + 1e-3), _profile_extent(part, s1 - 1e-3))
            out.append(dict(m=m, u=u, c=c, poly=part, seg=seg, zs=zs))
    return out


def side_region(faces, box, cover, overlap=0.05, past=1.0):
    """The side parts as one solid, the outline profile of the module continued outward to the box: every outer
    face extruded along its normal, from `overlap` behind it to `past` beyond the box, and at a convex corner of the
    outline the sector between the normals of its two faces with the z range of the corner."""
    from shapely.geometry import Point, Polygon
    x0, y0, x1, y1 = box
    corners = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]], float)
    big = 2.0 * (abs(x0) + abs(x1) + abs(y0) + abs(y1))
    sol, plans = [], []
    for f in faces:
        m, u, c = f["m"], f["u"], f["c"]
        L_ = float((corners @ m[:2]).max()) - c + past
        R = np.array([u, [0.0, 0.0, 1.0], m])
        E = m3.Manifold.extrude(m3.CrossSection(_rings(f["poly"]), m3.FillRule.EvenOdd), L_ + overlap)
        sol.append(E.translate([0.0, 0.0, c - overlap]).transform(np.c_[R.T, np.zeros(3)]))
        pa, pb = f["seg"]
        plans.append(Polygon([pa, pb, pb + L_ * m[:2], pa + L_ * m[:2]]).buffer(0))
    inner = cover.buffer(-0.01)
    ends = [(f, k) for f in faces for k in (0, 1)]
    for i, (f, k) in enumerate(ends):
        v = f["seg"][k]
        for g, l in ends[i + 1:]:
            if g is f or np.linalg.norm(v - g["seg"][l]) > 0.25:     # a corner (the TMS outline of WB 1.0 has
                continue                                                 # ends 0.09 mm apart there)
            bis = f["m"][:2] + g["m"][:2]
            if np.linalg.norm(bis) < 1e-6:
                continue
            bis = bis / np.linalg.norm(bis)
            q = Point(*(v + bis))
            if inner.contains(q) or any(pl.contains(q) for pl in plans):     # a concave corner
                continue
            za, zb = f["zs"][k], g["zs"][l]
            if za is None or zb is None:
                continue
            sector = Polygon([v, v + big * f["m"][:2], v + big * bis, v + big * g["m"][:2]]).buffer(0)
            sol.append(_prism(sector, min(za[0], zb[0]), max(za[1], zb[1])))
    return _union(sol) ^ _box([x0 - past, y0 - past, -1000.0], [x1 + past, y1 + past, 1000.0])


def _plan(M):
    """Plan of a manifold (its projection along z) as shapely geometry."""
    from shapely.geometry import Polygon
    geom = None
    for r in M.project().to_polygons():
        r = np.asarray(r)
        if len(r) < 3:
            continue
        P = Polygon(r).buffer(0)
        geom = P if geom is None else geom.symmetric_difference(P)
    return geom


def section_cuts(design, ex, ey, keeps):
    """(cuts_x, cuts_y) of the quarter [0, ex] x [0, ey] of the formwork (the cuts x = 0 and y = 0 always there).
    An axis with its cuts given (design.cuts_x, design.cuts_y) keeps them (each must lie in the quarter; a cut
    across the plan of the slit part or a placeholder is noted), unless they leave a segment off the bed: then that
    axis is cut automatically (noted).  For an axis left to None, the cuts are the fewest
    that make every segment fit the bed, sorted (a, b) <= sorted(bed x, bed y) (a segment may be turned on the bed):
    n equal segments, each cut then moved to the nearest line that clears keeps[0] (the whole plan of the slit part
    and the placeholders, c_cut around them), else the next of keeps (the slot the moulds wrap, the placeholders,
    nothing), with every segment still within the bed.  Returns (cuts_x, cuts_y, notes); raises ValueError when no
    sectioning fits, naming the segment that does not."""
    from shapely.geometry import LineString
    bed = sorted(design.bed[:2])
    fits = lambda a, b: min(a, b) <= bed[0] + 1e-6 and max(a, b) <= bed[1] + 1e-6
    spans = lambda cs, e: np.diff([0.0] + list(cs) + [e])

    def clear(c, along, keep):
        line = LineString([(c, -1), (c, ey + 1)]) if along == "x" else LineString([(-1, c), (ex + 1, c)])
        return not line.intersects(keep)

    notes = []

    def given(cs, e, along):
        out = sorted(float(c) for c in cs)
        for c in out:
            if not 0.0 < c < e:
                raise ValueError(f"the cut {along} = {c:g} mm lies outside the quarter, 0 < {along} < {e:.1f} mm")
            if not clear(c, along, keeps[0]):
                notes.append(f"the cut {along} = {c:g} mm crosses the plan of the slit part or a placeholder")
        return out

    def place(nominal, lo, hi, along):
        for i, keep in enumerate(keeps):
            for off in np.r_[0.0, np.repeat(np.arange(0.5, 400.0, 0.5), 2) * np.tile([1, -1], 799)]:
                c = nominal + off
                if lo <= c <= hi and clear(c, along, keep):
                    if i > 0:
                        notes.append(f"the cut {along} = {c:.1f} mm crosses the plan of the slit part"
                                     + (" and a placeholder" if i > 2 else ""))
                    return float(c)
        raise ValueError(f"no cut along {along} in [{lo:.1f}, {hi:.1f}] mm clears the slit part and the placeholders; "
                         f"give the cuts or a bigger bed")

    def auto(n, e, along, lim):
        cs = []
        for k in range(1, n):
            prev = cs[-1] if cs else 0.0
            lo, hi = max(e - lim * (n - k), prev + 10.0), min(prev + lim, e - 10.0)
            cs.append(place(e * k / n, lo, hi, along))
        return cs

    def solve(gx, gy):
        cx = given(gx, ex, "x") if gx is not None else None
        cy = given(gy, ey, "y") if gy is not None else None
        if cx is None or cy is None:
            best = None
            for nx in (range(1, 9) if cx is None else [len(cx) + 1]):
                for ny in (range(1, 9) if cy is None else [len(cy) + 1]):
                    sx = ex / nx if cx is None else max(spans(cx, ex))
                    sy = ey / ny if cy is None else max(spans(cy, ey))
                    if fits(sx, sy) and (best is None or nx * ny < best[0] * best[1]):
                        best = (nx, ny, sx, sy)
            if best is None:
                raise ValueError(f"no sectioning of the quarter {ex:.0f} x {ey:.0f} mm fits the bed {bed[0]:g} x "
                                 f"{bed[1]:g} mm with the cuts given")
            nx, ny, sx, sy = best
            lim_x, lim_y = (bed[0], bed[1]) if (sx <= bed[0] + 1e-6 and sy <= bed[1] + 1e-6) else (bed[1], bed[0])
            if cx is None:
                cx = auto(nx, ex, "x", lim_x if cy is None else (bed[1] if max(spans(cy, ey)) <= bed[0] else bed[0]))
            if cy is None:
                cy = auto(ny, ey, "y", lim_y if gx is None else (bed[1] if max(spans(cx, ex)) <= bed[0] else bed[0]))
        for i, a_ in enumerate(spans(cx, ex)):
            for j, b_ in enumerate(spans(cy, ey)):
                if not fits(a_, b_):
                    raise ValueError(f"the segment {i + 1}{j + 1} of the quarter, {a_:.0f} x {b_:.0f} mm, does not fit "
                                     f"the bed {bed[0]:g} x {bed[1]:g} mm: give more cuts or a bigger bed")
        return cx, cy

    # cuts given that leave a segment off the bed (they belong to another module, the 182.75 of WB 2.0 for a
    # longer one) give way to the automatic cuts along that axis, then along both
    gx, gy = design.cuts_x, design.cuts_y
    tries = [(gx, gy)] + ([(None, gy)] if gx is not None else []) + ([(gx, None)] if gy is not None else []) + \
        ([(None, None)] if gx is not None and gy is not None else [])
    for k, (tx, ty) in enumerate(tries):
        mark = len(notes)
        try:
            cx, cy = solve(tx, ty)
        except ValueError:
            del notes[mark:]
            if k == len(tries) - 1:
                raise
            continue
        for along, g, t in (("x", gx, tx), ("y", gy, ty)):
            if g is not None and t is None:
                notes.append(f"the cuts given along {along} do not fit the bed, automatic cuts used")
        return cx, cy, notes


def layout(wb, design):
    """The plan of the formwork: the cast module, the notch and the band strip where the two moulds meet at the
    slit part, the plate of the slit part, the outer end faces and the side region, and the segment cuts.
    Returns a dict."""
    from shapely.geometry import box as sbox, MultiPoint, Polygon, LineString
    from shapely.ops import unary_union
    wb._catalogue_ensure(design.cast)
    der = derived(design, wb)
    w_f, h_f = design.w_f, design.h_formwork
    Ms = module_solid(wb, design, openings=False)                    # the cast, with its tolerances
    Mn = module_solid(wb, design, openings=False, tolerances=False)  # the module the moulds and side parts follow
    mesh = to_trimesh(Mn)
    Xo, Yo, z_min, z_max = _outline(wb, design.cast)
    cls = _classify(mesh, wb, design)

    # the guides of the placeholders, in plan over the depth of the moulds
    axes = holes.hole_axes(wb, "E") if design.cast == "TMSEB" else []
    r_g = der["d_guide"] / 2 + 2.0
    z_lo_f, z_hi_f = z_min - h_f - 40.0, z_max + h_f + 40.0
    guides = []
    for p0, p1 in axes:
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        d = d if d[2] > 0 else -d
        a = p0 + (z_lo_f - p0[2]) / d[2] * d
        b = p0 + (z_hi_f - p0[2]) / d[2] * d
        guides.append(MultiPoint([a[:2], b[:2]]).convex_hull.buffer(r_g + 1.0))
    guide_plan = unary_union(guides)

    # the slot and the notch of the UR quarter, exactly, from the plan of the faces of the module (the faces in
    # the planes of the neighbour, the wedge at the notch, and the part of the quarter no face covers)
    rect_ur = sbox(0.0, 0.0, Xo, Yo)
    flat = [(T, c) for T, c, nrm in zip(mesh.triangles, cls, mesh.face_normals)
            if abs(nrm[2]) > 1e-6 and T[:, 0].max() > 0 and T[:, 1].max() > 0]          # reaching into the quarter
    clean = lambda g: g.buffer(0.01, join_style=2).buffer(-0.01, join_style=2).simplify(0.01)
    cover = unary_union([Polygon(T[:, :2]).buffer(1e-6) for T, c in flat if Polygon(T[:, :2]).area > 1e-9])
    foreign = unary_union([Polygon(T[:, :2]).buffer(1e-6) for T, c in flat if c is None
                           and Polygon(T[:, :2]).area > 1e-9])
    notch = clean(rect_ur.difference(cover))
    thin = clean(foreign.union(notch).intersection(rect_ur))
    if thin.is_empty:
        raise ValueError("the module has no slot, nothing for the slit part to form")

    # the side parts continue the outline profile of the module outward to the box of the formwork (outer_faces,
    # side_region); where neither the module nor a side part lies, the notch and the band strip, the two moulds
    # meet at the plate of the slit part
    box_full = (-Xo - w_f, -Yo - w_f, Xo + w_f, Yo + w_f)
    cover_full = unary_union([Polygon(T[:, :2]).buffer(1e-6) for T, nrm in zip(mesh.triangles, mesh.face_normals)
                              if abs(nrm[2]) > 1e-6 and Polygon(T[:, :2]).area > 1e-9])
    faces = outer_faces(mesh, cover_full, box_full)
    side_full = side_region(faces, box_full, cover_full)
    side_exact = side_region(faces, box_full, cover_full, overlap=0.0, past=0.0)
    box_ur = sbox(0.0, 0.0, Xo + w_f, Yo + w_f)
    side_plan = _plan(side_full ^ _box([0.0, 0.0, -1000.0], [Xo + w_f, Yo + w_f, 1000.0]))
    rest = box_ur.difference(cover)
    if side_plan is not None:
        rest = rest.difference(side_plan)
    rest = rest.buffer(-0.1, join_style=2).buffer(0.1, join_style=2)       # without the slivers between them,
    keep_notch = notch if side_plan is None else notch.difference(side_plan)  # but the notch exactly, thin as it is
    region = clean(unary_union([keep_notch] + [g for g in getattr(rest, "geoms", [rest]) if g.area > 1.0]))
    strip_x = strip_y = None

    # the slit part: its plate, whose lower and upper faces end the two moulds over the notch and the band strip,
    # and its plan over the depth of the moulds
    S = slab(wb, design)
    n = S["n"]
    split_lo = (S["d_lo"] / n[2], -n[0] / n[2], -n[1] / n[2])          # lower face of the plate
    split_up = (S["d_hi"] / n[2], -n[0] / n[2], -n[1] / n[2])          # upper face of the plate
    pts = []
    for y in (S["y_e"], Yo + w_f):
        for z in (z_lo_f, z_hi_f):
            for d in (S["d_lo"], S["d_hi"]):
                pts.append(((d - n[1] * y - n[2] * z) / n[0], y))
    plate_plan = MultiPoint(pts).convex_hull.intersection(sbox(0, 0, Xo + w_f, Yo + w_f))
    for g in getattr(region, "geoms", [region]):
        if g.area > 1.0 and not g.intersects(thin.buffer(0.5)):
            b = g.bounds
            raise ValueError(f"the outline of this module leaves a gap at x {b[0]:.0f}-{b[2]:.0f}, y {b[1]:.0f}-{b[3]:.0f} "
                             f"mm that is neither the slot nor closed by a side part (an outline of inclined end "
                             f"faces is not followed yet)")

    # segment cuts of the quarter (besides x = 0 and y = 0): the cuts given, else as few as make every segment fit
    # the bed, each moved off the slit part and off the holes of the placeholders by c_cut
    from shapely.geometry import Polygon as _Poly
    keeps = (plate_plan.buffer(design.c_cut).union(guide_plan.buffer(design.c_cut)),   # off the whole plate, else
             region.buffer(20.0).union(guide_plan.buffer(design.c_cut)),             # off the slot the moulds wrap,
             guide_plan.buffer(design.c_cut), _Poly())                               # else off the placeholders
    cuts_x, cuts_y, cut_notes = section_cuts(design, Xo + w_f, Yo + w_f, keeps)
    nx, ny = len(cuts_x) + 1, len(cuts_y) + 1

    return dict(der=der, mesh=mesh, solid=Ms, nominal=Mn, X=Xo, Y=Yo, z_min=z_min, z_max=z_max, axes=axes, guides=guide_plan,
                thin=thin, notch=notch, region=region, split_lo=split_lo, split_up=split_up, slab=S, plate_plan=plate_plan,
                strip_x=strip_x, strip_y=strip_y, cuts_x=cuts_x, cuts_y=cuts_y, cut_notes=cut_notes, faces=faces,
                side=side_full,
                side_exact=side_exact,
                n_seg=(nx, ny))


# ── side parts ───────────────────────────────────────────────────────────────

def _profile_extent(P, s):
    """(z_lo, z_hi) of the profile on the vertical line s."""
    from shapely.geometry import LineString
    seg = P.intersection(LineString([(s, -1e4), (s, 1e4)]))
    if seg.is_empty:
        return None
    b = seg.bounds
    return b[1], b[3]


def side_parts(L, design):
    """{name: dict(axis, interval, plan, solid)} of the UR quarter: the side region (side_region, from the end faces
    exactly to the box) in the quarter, split where the faces that look along y end (the parts along y keep the
    corner) and at the segment cuts."""
    w_f, Xo, Yo = design.w_f, L["X"], L["Y"]
    S = L["side_exact"] ^ _box([0.0, 0.0, -1000.0], [Xo + w_f, Yo + w_f, 1000.0])
    y_faces = [f for f in L["faces"] if abs(f["m"][1]) > abs(f["m"][0]) and f["m"][1] > 0
               and max(f["seg"][0][0], f["seg"][1][0]) > 1e-6]
    y_s = min(min(f["seg"][0][1], f["seg"][1][1]) for f in y_faces) if y_faces else Yo
    out = {}
    for axis, part, cuts, hi in (("y", _halfspace(S, [0.0, 1.0, 0.0], y_s), L["cuts_x"], Xo + w_f),
                                 ("x", _halfspace(S, [0.0, -1.0, 0.0], -y_s), L["cuts_y"], y_s)):
        k = 1
        lines = [0.0] + [c for c in cuts if c < hi] + [hi]
        for a_, b_ in zip(lines[:-1], lines[1:]):
            B = _box([a_, -1.0, -1000.0], [b_, Yo + w_f + 1.0, 1000.0]) if axis == "y" else \
                _box([-1.0, a_, -1000.0], [Xo + w_f + 1.0, b_, 1000.0])
            for c in (part ^ B).decompose():
                if c.volume() < 1.0:
                    continue
                plan = _plan(c)
                lo, hi_ = (plan.bounds[0], plan.bounds[2]) if axis == "y" else (plan.bounds[1], plan.bounds[3])
                out[f"{axis}{k}"] = dict(axis=axis, interval=(lo, hi_), plan=plan, solid=c)
                k += 1
    return out


def _faces_at(mesh, x, y):
    """(z_top, n_top, z_bot, n_bot) of a closed mesh over the plan point (x, y): the highest face looking up and the
    lowest face looking down, both normals with n_z > 0; None where the point is off the mesh."""
    T, N = mesh.triangles, mesh.face_normals
    A, B, C = T[:, 0, :2], T[:, 1, :2], T[:, 2, :2]
    p = np.array([x, y])
    cr = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    s1, s2, s3 = cr(B - A, p - A), cr(C - B, p - B), cr(A - C, p - C)
    ok = (np.abs(N[:, 2]) > 1e-6) & (np.abs(cr(B - A, C - A)) > 1e-9)
    ok &= ((s1 >= -1e-9) & (s2 >= -1e-9) & (s3 >= -1e-9)) | ((s1 <= 1e-9) & (s2 <= 1e-9) & (s3 <= 1e-9))
    nz = np.where(np.abs(N[:, 2]) > 1e-9, N[:, 2], 1.0)
    z = (np.einsum("ij,ij->i", N, T[:, 0]) - N[:, 0] * x - N[:, 1] * y) / nz
    up, dn = ok & (N[:, 2] > 0), ok & (N[:, 2] < 0)
    if not up.any() or not dn.any():
        return None
    i = np.flatnonzero(up)[np.argmax(z[up])]
    j = np.flatnonzero(dn)[np.argmin(z[dn])]
    return float(z[i]), N[i], float(z[j]), -N[j]


def _side_bolts(L, design, der, sp, keep, avoid=None):
    """The bolts of the side parts of the UR quarter.  Each crosses the border of the two moulds where it lies on
    a side part: along the normal a of the face there (the facet at the end of the module continued outward, so a
    is normal to the end of the side part, (0, 0.21, 0.98) along x = X for WB 2.0 and e_z where the face is
    horizontal), through the upper shell and the side part into a Ruthex insert set into the lower shell from its
    contact face, the head on the back of the upper shell (parallel to the face, so flat).  On the middle line of
    each side part, at most s_b apart, where the two faces of the side part are one plane each along the bolt and
    r_s + 1 to either side of it, from w_f / 2 off the ends of the side part (as the 3dm), off keep (the
    placeholders) and off the path of the slit part (avoid, a manifold).  {key: [dict(c, a, s, ...)]} with c the point of the axis halfway through the side part."""
    from shapely.geometry import Point
    h_f, w_f, r_s = design.h_formwork, design.w_f, der["r_s"]
    out = {}
    for key, d in sp.items():
        m = to_trimesh(d["solid"])
        lo_s, hi_s = d["interval"]
        along = np.array([1.0, 0.0, 0.0]) if d["axis"] == "y" else np.array([0.0, 1.0, 0.0])
        c_across = (L["Y"] if d["axis"] == "y" else L["X"]) + w_f / 2
        good = []
        for c in np.arange(lo_s + w_f / 2, hi_s - w_f / 2 + 1e-9, 0.5):
            xy = (c, c_across) if d["axis"] == "y" else (c_across, c)
            if not d["plan"].contains(Point(*xy).buffer(der["d_hole"] / 2 + 2.0)) or keep.buffer(der["d_cb"]).contains(Point(*xy)):
                continue
            f = _faces_at(m, *xy)
            if f is None or abs(f[1] @ f[3] - 1.0) > 1e-6:
                continue
            a = f[1] / np.linalg.norm(f[1])
            q = np.array([xy[0], xy[1], 0.5 * (f[0] + f[2])])
            s_back = float(a @ (np.array([xy[0], xy[1], f[0]]) - q)) + h_f * a[2]
            s_lo = float(a @ (np.array([xy[0], xy[1], f[2]]) - q)) - h_f * a[2]
            plane = True
            for s_ in (s_lo, s_back):                       # one plane each, along the bolt and r_s + 1 aside
                for o in (-(r_s + 1.0), 0.0, r_s + 1.0):
                    pt = q + s_ * a + o * along
                    g = _faces_at(m, pt[0], pt[1])
                    if g is None or abs(g[1] @ a - 1.0) > 1e-6 or abs(g[3] @ a - 1.0) > 1e-6:
                        plane = False
            if plane and avoid is not None:              # off the path of the slit part, head included
                C = _cylinder(q + (s_lo - 1.0) * a, q + (s_back + 2 * r_s) * a, r_s + 1.0, 16)
                plane = volume(C ^ avoid) < 1e-3
            if plane:
                s_bot = float(a @ (np.array([xy[0], xy[1], f[2]]) - q))
                good.append(dict(c=c, q=q, a=a, s_back=s_back, s_bot=s_bot, s_lo=s_lo))
        keep_c = _thin([g["c"] for g in good], design.s_b)
        out[key] = [g for g in good if g["c"] in keep_c]
    return out


def band_solids(L, design):
    """The side region of the whole module (side_region): from 0.05 mm behind the end faces to 1 mm past the box,
    so that in the union with the module and in the sweeps of the moulds it overlaps instead of touching."""
    return [L["side"]]


def _thin(values, s_max):
    """Of the sorted candidate positions, the first, the last and between them as few as keep every gap at most
    s_max, spread evenly: k = ceil((last - first) / s_max) + 1 targets at equal spacing, each moved to the nearest
    candidate."""
    v = sorted(values)
    if len(v) <= 2:
        return v
    k = int(math.ceil((v[-1] - v[0]) / s_max - 1e-9)) + 1
    out = []
    for target in np.linspace(v[0], v[-1], k):
        c = min(v, key=lambda x: abs(x - target))
        if c not in out:
            out.append(c)
    return sorted(out)


# ── the moulds ───────────────────────────────────────────────────────────────

def _sweep(M, up, z_far):
    """M with everything above it (up) or below it: the union of M and of the vertical prisms from its downward
    (upward) faces to z = +-z_far."""
    t = to_trimesh(M)
    N, A = t.face_normals, t.area_faces
    sel = ((N[:, 2] < -1e-7) if up else (N[:, 2] > 1e-7)) & (A > 1e-8)
    prisms = []
    for T in t.triangles[sel]:
        far = T.copy()
        far[:, 2] = z_far if up else -z_far
        H = _hull(np.vstack([T, far]))
        if not H.is_empty():
            prisms.append(H)
    return _union([M] + prisms)


@dataclass
class _Frame:
    """One mould built in its own frame, where it lies below the module (the upper mould: the module flipped)."""
    name: str
    block: object = None        # everything under the contact face
    shell: object = None        # the contact face extruded by h_formwork
    top: object = None          # raster of the contact face
    z_b: float = 0.0
    solid: object = None        # shell and walls, with the holes
    holes: list = field(default_factory=list)
    block_full: object = None   # the block before it is cut at the base plane
    cuts: list = field(default_factory=list)
    over: object = None         # the module and the side parts with everything over them, in the frame


def _raster(design, L, step):
    w_f = design.w_f
    xs = np.arange(-L["X"] - w_f + step / 2, L["X"] + w_f, step)
    ys = np.arange(-L["Y"] - w_f + step / 2, L["Y"] + w_f, step)
    return xs, ys


def _seat(F, x, y, r, depth):
    """depth under the lowest point of the contact face in the disc of radius r around (x, y): the seat of a head
    on the back of the shell, depth = h_formwork."""
    xs, ys, top = F.top
    T = top[np.ix_(np.abs(ys - y) <= r, np.abs(xs - x) <= r)]
    return float(np.nanmin(T)) - depth


def _cliff_walls(block, outer, t_w, h_f, cast, skip=None, t_skip=2.0, offset=0.4):
    """Walls along the cliffs of the contact face, the vertical faces of the block, built face by face in the
    plane of the face, (a, z) with a along the face.  The shell covers a cliff down to h_f under its top edge, so a
    cliff up to h_f high needs nothing; below that the face is open (U).  Where the concrete lies in front of the
    open part (C, the section of the cast module offset / 2 in front of the face), the wall is that region
    U and C swept t_w up and down in the plane (down to the shell under the concrete, up over the end of the other
    mould), extruded t_w behind the face.  So every wall is a straight extrusion of one
    polygon, and the rest of a cliff, facing the plate of a slit part or nothing, stays open.  A face with every
    corner inside the plate of a slit part (skip(point) True) only needs t_skip, the plate fills the rest."""
    from shapely.affinity import translate
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    t = to_trimesh(block)
    x0, y0, x1, y1 = outer
    faces = []                                            # [m, c, triangles] per plane m . p = c
    for T, n in zip(t.triangles, t.face_normals):
        if abs(n[2]) > 1e-4 or math.hypot(n[0], n[1]) < 0.5:          # vertical faces only, no degenerate ones
            continue
        P = T[:, :2]
        if (np.all(np.abs(P[:, 0] - x0) < 1e-6) or np.all(np.abs(P[:, 0] - x1) < 1e-6)
                or np.all(np.abs(P[:, 1] - y0) < 1e-6) or np.all(np.abs(P[:, 1] - y1) < 1e-6)):
            continue
        m = np.array([n[0], n[1], 0.0]) / math.hypot(n[0], n[1])          # horizontal, out of the block
        c = float(m @ T.mean(axis=0))
        for g in faces:
            if g[0] @ m > 1 - 1e-6 and abs(g[1] - c) < 0.01:
                g[2].append(T)
                break
        else:
            faces.append([m, c, [T]])
    out = []
    for m, c, tris in faces:
        u = np.array([-m[1], m[0], 0.0])                  # (u, e_z, m) right-handed
        R = np.array([u, [0.0, 0.0, 1.0], m])
        Q = [np.c_[T @ u, T[:, 2]] for T in tris]
        F2 = unary_union([Polygon(P).buffer(0) for P in Q
                          if abs((P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1])
                                 - (P[2, 0] - P[0, 0]) * (P[1, 1] - P[0, 1])) > 1e-6])   # without degenerate ones
        if F2.area < 1.0:
            continue
        U2 = F2.intersection(translate(F2, 0.0, -h_f))   # open: the face goes on h_f higher
        if U2.area < 1.0:
            continue
        C2 = _plane_section(cast, R, c + offset / 2)
        if C2 is None:
            continue
        N2 = U2.intersection(C2)
        N2 = unary_union([g for g in getattr(N2, "geoms", [N2]) if g.geom_type in ("Polygon", "MultiPolygon")])
        if N2.is_empty or N2.area < 1.0:
            continue
        w = t_skip if (skip is not None and all(skip(v) for T in tris for v in T)) else t_w
        W2 = _sweep_z(N2, t_w).buffer(0.5, join_style=2)          # and 0.5 along the face, over the corners
        E = m3.Manifold.extrude(m3.CrossSection(_rings(W2), m3.FillRule.EvenOdd), w).translate([0.0, 0.0, c - w])
        out.append(E.transform(np.c_[R.T, np.zeros(3)]))
    return out


def _sweep_z(P, d):
    """Plane polygon P swept from -d to +d along the second coordinate (the Minkowski sum with that segment)."""
    from shapely.affinity import translate
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    parts = [translate(P, 0.0, -d), translate(P, 0.0, d)]
    for g in getattr(P, "geoms", [P]):
        for ring in [g.exterior] + list(g.interiors):
            C = np.asarray(ring.coords)
            for a, b in zip(C[:-1], C[1:]):
                q = Polygon([(a[0], a[1] - d), (b[0], b[1] - d), (b[0], b[1] + d), (a[0], a[1] + d)])
                if q.area > 1e-9:
                    parts.append(q)
    return unary_union(parts + [P])


def _frame_mould(name, M_ext, regions, L, design, der, outer, z_far, bolts, guides, openings, step, flip=False,
                 cast=None):
    """The mould below M_ext in its frame.  The block is everything below the module and the side parts, and on
    the lines of the notch and the band strip, where nothing lies, everything below the plate of the slit part.
    The mould is the block's top, the contact face, extruded down by h_formwork, with walls along the cliffs of the
    contact face that face the concrete, and the places of the holes left open: the side bolts and the
    placeholders of the bolt openings."""
    F = _Frame(name)
    x0, y0, x1, y1 = outer
    h_f = design.h_formwork
    up = _sweep(M_ext, True, z_far)
    dn = _sweep(M_ext, False, z_far)
    F.over = up                                           # the module, the side parts and all over them
    H = _union([_above(_prism(R.buffer(1.0, join_style=2), -z_far, z_far), P) for R, P in regions])
    block = _clean(_minus(_box([x0, y0, -z_far + 10.0], [x1, y1, z_far - 1.0]), [up, _minus(H, [dn])]))
    xs, ys = _raster(design, L, step)
    _, hi, _, _ = heights(to_trimesh(block), xs, ys)
    F.top = (xs, ys, hi)
    F.z_b = float(np.nanmin(hi)) - h_f
    S = L["slab"]

    def in_slab(c):                                       # inside the plate of a slit part
        p = np.array([abs(c[0]), abs(c[1]), -c[2] if flip else c[2]])
        return S["d_lo"] - 1e-3 <= S["n"] @ p <= S["d_hi"] + 1e-3 and p[1] >= S["y_e"] - 1e-3

    walls = _cliff_walls(block, outer, h_f, h_f, cast, skip=in_slab)
    F.block_full = block
    block = _halfspace(block, [0.0, 0.0, 1.0], F.z_b)
    F.block = block
    F.shell = _minus(block, [block.translate([0.0, 0.0, -h_f])])
    parts = [F.shell] + [w ^ block for w in walls]
    big = 2000.0
    cuts = []
    for (x, y) in bolts:
        z_s = _seat(F, x, y, der["d_cb"] / 2, h_f)
        cuts.append(_cylinder([x, y, -big], [x, y, big], der["d_hole"] / 2, 24))
        F.holes.append(("side bolt", x, y, z_s))
    z_lo = min(F.z_b, -design.z_top if flip else F.z_b) - 50.0     # over the heights of the mould and its flanges
    z_hi = float(np.nanmax(hi)) + 50.0                                 # only (an axis nearly along z made a cylinder
    for p0, d in guides:                                               # 800 long that broke a Boolean, e_y short)
        cuts.append(_cylinder(p0 + (z_lo - p0[2]) / d[2] * d, p0 + (z_hi - p0[2]) / d[2] * d, der["d_guide"] / 2, 48))
    for (x, y, r, kind) in openings:
        cuts.append(_cylinder([x, y, -big], [x, y, big], r, 32))
        F.holes.append((kind, x, y, None))
    F.cuts = cuts
    F.solid = _clean(_minus(_union(parts), cuts))
    return F


# ── the slit part ────────────────────────────────────────────────────────────

def _slit_system(L, design, der, wb):
    """The slit part of the UR quarter and the two clamp bars of the upper mould that hold it, as formwork_v3.3dm.
    With n the normal of the plate (and of facet V), n6 the normal of facet VI, c = n . n6 and w = (n - c n6) /
    sqrt(1 - c^2) the direction normal to n6 towards +n (w . x = (n . x - c n6 . x) / sqrt(1 - c^2)):

        slit part   slit_solid: n . x in [d_lo, d_hi], n6 . x in [d6_lo - e_slit n6_z, b6], from the end face of
                    the slot moved back by c_e (at y = y_0) to y = Y + w_f
        bars        n6 . x in [m6, b6], m6 = d6_up + h_formwork n6_z the back of the upper mould over VI, b6 =
                    m6 + h_bar: standing on it.  Upper bar n . x >= d_hi and w . x <= w_up, w_up = (d_hi + t_bar -
                    c m6) / sqrt(1 - c^2), lower bar n . x <= d_lo and w . x >= w_lo, w_lo = (d_lo - t_bar - c b6) /
                    sqrt(1 - c^2): the outer faces normal to VI, t_bar off the part (along n) at the foot of the upper
                    and the top of the lower bar.  y in [y_0 + y_bar, y_0 + y_bar + l_bar] each.

    Two M5 bolts go along the lines y = y_0 + y_clamp, n6 . x = m6 + h_bar / 2: parallel to VI at mid-height of
    the bars, a = e_y x n6 (30 deg off z for WB 2.0, as the holes of the 3dm), from the outer face of the upper bar
    through the slit part into a Ruthex insert set into the lower bar from its face on the part (the clearance
    hole goes on through that bar).  Returns the part, the region its path along t sweeps, the bars, the cuts of
    the upper mould, the bolts and the z range of the part."""
    S = L["slab"]
    n, t = S["n"], S["t"]
    Xo, Yo, w_f, h_f = L["X"], L["Y"], design.w_f, design.h_formwork
    n6, d6_lo = facet_plane(wb, "VI", "lower")
    _, d6_up = facet_plane(wb, "VI", "upper")
    m6 = d6_up + h_f * n6[2]
    b6 = m6 + design.h_bar
    c = float(n @ n6)
    sq = math.sqrt(1.0 - c * c)
    w = (n - c * n6) / sq
    part0 = slit_solid(wb, design, S)
    y_0 = float(part0.bounding_box()[1])
    big = _box([-50.0, -50.0, -500.0], [Xo + 400.0, Yo + w_f + 400.0, 500.0])
    slab_ = _halfspace(_halfspace(big, n6, m6 - 0.1 * n6[2]), -n6, -b6)     # 0.1 into the shell they stand on

    def ends(B, y_a):
        return _halfspace(_halfspace(B, [0.0, 1.0, 0.0], y_0 + y_a), [0.0, -1.0, 0.0], -(y_0 + y_a + design.l_bar))

    w_up = (S["d_hi"] + design.t_bar - c * m6) / sq
    w_lo = (S["d_lo"] - design.t_bar - c * b6) / sq
    # 0.05 into the slit part, trimmed by its path (a face shared with the path left a sheet)
    bar_up = ends(_halfspace(_halfspace(slab_, n, S["d_hi"] - 0.05), -w, -w_up), design.y_bar[0])
    bar_lo = ends(_halfspace(_halfspace(slab_, -n, -(S["d_lo"] + 0.05)), w, w_lo), design.y_bar[1])
    bars = [bar_up, bar_lo]
    a = np.cross([0.0, 1.0, 0.0], n6)
    a = a / np.linalg.norm(a)
    a = a if a[2] > 0 else -a
    an = float(a @ n)
    aw = float(a @ w)
    cuts, part_cuts, out = [], [], []
    for y_c in design.y_clamp:
        p = np.linalg.solve(np.array([n, n6, [0.0, 1.0, 0.0]]), [S["d_hi"], m6 + design.h_bar / 2, y_0 + y_c])
        s_out = (w_up - w @ p) / aw                       # outer face of the upper bar, where the head sits
        s_lo = (S["d_lo"] - n @ p) / an                   # face of the lower bar on the part
        s_end = (w_lo - w @ p) / aw                       # outer face of the lower bar
        hole = _cylinder(p + (s_end - 1.0) * a, p + (s_out + 1.0) * a, der["d_hole"] / 2, 24)
        cuts += [hole, _cylinder(p + (s_lo + 0.5) * a, p + (s_lo - der["l_ins"]) * a, der["d_ins"] / 2, 24)]
        part_cuts.append(hole)
        out.append(dict(p=p + s_out * a, a=-a, length=float(s_out - s_lo) + design.insert[1]))
    part = _clean(_minus(part0, part_cuts))
    bb = part.bounding_box()
    Vp = np.asarray(part.to_mesh64().vert_properties)[:, :3]
    e = np.cross(n, n6)                                  # 2 mm past the outer face, which it then cuts through,
    Vp = np.vstack([Vp, Vp + 2.0 * e / e[1]])            # along the edge of the plate (e_y moved it off n by 0.4)
    s_out = (L["z_max"] + h_f + design.h_bar + 100.0 - float(Vp[:, 2].min())) / t[2]   # until it is clear of the molds
    path = _hull(np.vstack([Vp + s_ * t for s_ in (0.0, s_out)]))
    return part, path, bars, cuts, out, (bb[2], bb[5])


def _wedge_zone(L, design, wb, over=None):
    """The two molds beside the end of the slot of the UR quarter, as formwork_v3.3dm: the region on the side of
    the slit part where the module ends in the wedge of the extended facets (the face of the TMSE that lies in no
    facet plane, n_w . x = p_w, between the fold with facet A, IV for WB 2.0, and its ridge) and, past the ridge,
    in the notch where no face of the module lies.  There the shells do not follow the faces: the molds meet on the
    plane of the wedge, carried on past the ridge to the slit part, the back of the upper one is the lower of the
    backs of the plates of facet A and of facet VI (on which the clamp bars stand), the back of the lower one the
    back of the plate of facet A, carried on,

        upper   n_w . x >= p_w,  n_A . x <= p_A^top + t_f n_A,z,  n_VI . x <= p_VI^top + t_f n_VI,z
        lower   n_w . x <= p_w,  n_A . x >= p_A^bot - t_f n_A,z

    both on the side n_V . x >= p_V^top of the slit part, from the fold x = x_f and the start y = y_w of the
    wedge to the outline y = Y, and the lower one less the module and the side parts.  Past the outline, over the
    strips, every one of these planes is its trace at y = Y carried on along y, (n_x, 0, n_z) . x = p - n_y Y, as
    the side parts carry on the profile of the module.  Returns (upper, lower, zone)
    of the UR quarter, the zone being the region they replace in the molds, or None for a module without a wedge."""
    mesh, S = L["mesh"], L["slab"]
    nV = S["n"]
    cls = _classify(mesh, wb, design)
    tris = []
    for T, c, n in zip(mesh.triangles, cls, mesh.face_normals):
        m = n / np.linalg.norm(n)
        if (c is None and m[2] > 0.1 and T[:, 0].min() > -1e-6 and T[:, 1].min() > -1e-6
                and abs(m @ nV) < 1 - 1e-4 and abs(np.cross(T[1] - T[0], T[2] - T[0])[2]) > 1e-6):
            tris.append((T, m))
    if not tris:
        return None
    nw = tris[int(np.argmax([abs(np.cross(T[1] - T[0], T[2] - T[0])[2]) for T, _ in tris]))][1]
    P = np.vstack([T for T, m in tris if m @ nw > 1 - 1e-6])
    pw = float(np.mean(P @ nw))
    x_f, y_w = float(P[:, 0].min()), float(P[:, 1].min())

    def facet_of(Q):                                   # the facet whose upper plane holds the points Q
        for n_, d_, f_, s_, q_ in facet_planes(wb):
            if q_ == "UR" and s_ == "upper" and np.all(np.abs(Q @ n_ - d_) < 1e-3):
                return f_
        return None

    A = facet_of(P[np.abs(P[:, 0] - x_f) < 1e-3])
    B = "VI"                                           # across the slit, the clamp bars stand on it (the lower edge
    if A is None:                                      # of the wedge lies on it for WB 2.0, on A for a short a)
        return None
    # the lower face of the wedge (the face of the TMSE under it in no facet plane), with its normal upward
    low = []
    for T, c, n in zip(mesh.triangles, cls, mesh.face_normals):
        m = -n / np.linalg.norm(n)
        if (c is None and m[2] > 0.1 and T[:, 0].min() > -1e-6 and T[:, 1].min() > -1e-6
                and abs(m @ nV) < 1 - 1e-4 and abs(np.cross(T[1] - T[0], T[2] - T[0])[2]) > 1e-6):
            low.append((T, m))
    t_f, Yo = design.h_formwork, L["Y"]
    n_A, p_Alo = facet_plane(wb, A, "lower")
    planes_up, planes_lo = [(nw, pw)], [(-nw, -pw)]           # n . x >= d
    for f_ in dict.fromkeys((A, B)):
        n_, p_up = facet_plane(wb, f_, "upper")
        planes_up.append((-n_, -(p_up + t_f * n_[2])))
    planes_lo.append((n_A, p_Alo - t_f * n_A[2]))
    planes_up.append((n_A, p_Alo - t_f * n_A[2]))            # the tip of the upper block ends on the lower back
    n_free = len(planes_lo)                                  # the planes before the lower face of the wedge
    if low:                                                  # the lower block under the wedge and the side part
        nl = low[int(np.argmax([abs(np.cross(T[1] - T[0], T[2] - T[0])[2]) for T, _ in low]))][1]
        Pl = np.vstack([T for T, m in low if m @ nl > 1 - 1e-6])
        planes_lo.append((-nl, -float(np.mean(Pl @ nl))))
    ups, los, frees = [], [], []
    for y0_, y1_, past in ((y_w, Yo, False), (Yo, Yo + design.w_f, True)):
        big = _box([x_f, y0_, -500.0], [L["X"] + design.w_f, y1_, 500.0])
        zone = _halfspace(big, nV, S["d_hi"] - 0.05)          # 0.05 into the slit part, trimmed by its path
        up, lo = zone, zone
        for (n_, d_), M_ in ((pl, "up") for pl in planes_up):
            if past:
                n_, d_ = np.array([n_[0], 0.0, n_[2]]), d_ - n_[1] * Yo
            up = _halfspace(up, n_, d_)
        for i_, (n_, d_) in enumerate(planes_lo):
            if past:
                n_, d_ = np.array([n_[0], 0.0, n_[2]]), d_ - n_[1] * Yo
            lo = _halfspace(lo, n_, d_)
            if i_ == n_free - 1:
                frees.append(lo)
        ups.append(up)
        los.append(lo)
    lo, up = _union(los), _union(ups)
    # the module and the side parts lie over the plane of the wedge and over its lower face, so nothing is taken
    # out of the two blocks (a face shared with them left a sheet); a module that reaches into them is taken out
    for M_ in (L["nominal"], L["side"]):
        if volume(lo ^ M_) > 1.0:
            lo = _minus(lo, [M_])
        if volume(up ^ M_) > 1.0:
            up = _minus(up, [M_])
    lo, up = _clean(lo), _clean(up)
    # under another face of the module that looks down beside the wedge, lower than the plane of its lower face,
    # the block reaches up to the module: the block without that plane, less the module, the side parts and all
    # over them (over, from the lower mold), where that is more (a long: a pocket of 0.25 at the start of the wedge)
    if over is not None and low:
        full = _clean(_minus(_union(frees), [over]))
        if volume(full) > volume(lo) + 1.0:
            lo = full
    # the shells give way 0.5 mm inside the fold and the start of the wedge, so that the two solids overlap them
    # there (on a face they only touch, the Boolean keeps them apart)
    zone = _halfspace(_box([x_f + 0.5, y_w + 0.5, -500.0], [L["X"] + design.w_f + 1.0, Yo + design.w_f + 1.0, 500.0]),
                      nV, S["d_hi"])
    # on the other side of the slit part, over the notch, the band strip and the plan strip of the slot walls (from
    # the start of the slit part), the lower mold does not follow the slit part down either: the plate of facet B
    # under the concrete there is carried on to the slit part, p_B^bot - t_f n_B,z <= n_B . x <= p_B^bot (traces
    # carried on along y past the outline)
    from shapely.geometry import box as sbox
    nB6, pB6 = facet_plane(wb, B, "upper")
    xyz = np.linalg.solve(np.array([[1.0, 0.0, 0.0], nV, nB6]), [x_f, S["d_hi"], pB6 + t_f * nB6[2]])
    y_s = min(float(xyz[1]), y_w)                      # where the back of VI meets the slit part on the fold
    y_p = S["y_e"] - design.c_e                       # the start of the slit part
    strip = L["thin"].intersection(sbox(-1e4, y_s - 1.0, 1e4, y_w + 0.5))      # the plan strip of the slot walls
    R = L["region"].buffer(1.0, join_style=2).intersection(sbox(x_f + 0.5, y_w + 0.5, 1e4, 1e4))
    strip_all = L["thin"].intersection(sbox(-1e4, y_p, 1e4, y_w + 0.5))
    if not strip_all.is_empty:
        R = R.union(strip_all.buffer(1.0, join_style=2).intersection(sbox(-1e4, y_p, 1e4, y_w + 0.5)))
    below, plate = None, None
    if not R.is_empty:
        # the cut reaches under the lower faces of the two facets along the slot only, V and B (VI), not under any
        # other: past a step of the outline (c long) the 1 mm of R took a strip from under the edge of facet VII
        from shapely.geometry import Polygon as sPoly
        from shapely.ops import unary_union as s_union
        facets_lo = s_union([sPoly(T[:, :2]).buffer(1e-6) for T, c, n in zip(mesh.triangles, cls, mesh.face_normals)
                             if c is not None and c[0] not in ("V", B) and n[2] < -1e-6
                             and sPoly(T[:, :2]).area > 1e-9])
        R_cut = R.difference(facets_lo) if R.difference(facets_lo).area < R.area - 1e-3 else R
        below = _halfspace(_prism(R_cut, -500.0, 500.0), -nV, -(S["d_lo"] + 0.01))
        nB, pB = facet_plane(wb, B, "lower")
        parts_ = []
        for y0_, y1_, past in ((y_p, Yo, False), (Yo, Yo + design.w_f, True)):
            n_, d_ = (np.array([nB[0], 0.0, nB[2]]), pB - nB[1] * Yo) if past else (nB, pB)
            Pq = _prism(R.buffer(0.5, join_style=2).intersection(
                sbox(-1e4, max(y0_ - 0.5, y_p), 1e4, min(y1_ + 0.5, Yo + design.w_f))), -500.0, 500.0)
            Pq = _halfspace(_halfspace(Pq, -n_, -d_), n_, d_ - t_f * n_[2])
            parts_.append(_halfspace(Pq, -nV, -(S["d_lo"] + 0.05)))   # 0.05 into the slit part
        plate = _clean(_minus(_union(parts_), [L["nominal"], L["side"]]))
        lo = _union([lo, plate])
        # and over the plan of the slit part nothing of the lower mold is left on that side under the back of the
        # plate of B (the walls along the cliffs of the slot walls left a fin 1 mm wide there).  Only the plan of the
        # part itself: the plate plan reaches over facets that lie lower than that back (a = 135: their whole mold)
        foot_plan = _plan(slit_solid(wb, design, S)).buffer(2.0, join_style=2)
        feet = []
        for y0_, y1_, past in ((y_p, Yo, False), (Yo, Yo + design.w_f + 5.0, True)):
            n_, d_ = (np.array([nB[0], 0.0, nB[2]]), pB - nB[1] * Yo) if past else (nB, pB)
            ft = _prism(foot_plan.intersection(sbox(-1e4, y0_, 1e4, y1_)), -500.0, 500.0)
            feet.append(_halfspace(_halfspace(ft, -nV, -(S["d_lo"] + 0.01)), -n_, -(d_ - t_f * n_[2] - 0.01)))
        below = _union([below] + feet)
    # before the wedge, from where the back of the plate of VI meets the slit part on the fold x = x_f, the
    # upper mold over the module and over the strip of the slot walls is filled up to the same backs (the module
    # itself is its contact face there)
    before = None
    if y_s < y_w:
        x_b = min(x_f, strip.bounds[0] - 1.0) if not strip.is_empty else x_f
        before = _halfspace(_box([x_b, y_s - 1.0, -500.0], [L["X"] + design.w_f, y_w + 0.5, 500.0]), nV,
                            S["d_hi"] - 0.05)
        for n_, d_ in planes_up[1:]:
            before = _halfspace(before, n_, d_)
    return up, lo, zone, below, before, dict(n_w=nw, p_w=pw, x_f=x_f, y_w=y_w, y_s=y_s, A=A, B=B)


def _flange_bands(L, design):
    """Plan of the flanges: a band t_flange wide on each side of every segment cut (x = 0, +-cuts_x, y = 0,
    +-cuts_y), each in its own segment, within the outline |x| <= X, |y| <= Y (the strips over the side parts stay
    the shell, as the 3dm)."""
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union
    t_fl, Xo, Yo = design.t_flange, L["X"], L["Y"]
    bands = [sbox(c - t_fl, -Yo, c + t_fl, Yo) for c in _cut_lines(L, "x")]
    bands += [sbox(-Xo, c - t_fl, Xo, c + t_fl) for c in _cut_lines(L, "y")]
    return unary_union(bands).intersection(sbox(-Xo, -Yo, Xo, Yo))


def _leg_bands(L, design):
    """Plan of the legs of the lower mould: the outer t_flange of the strips along x = +-X (x in +-[X + w_f -
    t_flange, X + w_f]), |y| <= Y, as the 3dm."""
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union
    x1, Yo = L["X"] + design.w_f, L["Y"]
    return unary_union([sbox(x1 - design.t_flange, -Yo, x1, Yo), sbox(-x1, -Yo, -x1 + design.t_flange, Yo)])


def _cut_lines(L, axis):
    cuts = L["cuts_x"] if axis == "x" else L["cuts_y"]
    return [0.0] + [c * s for c in cuts for s in (1, -1)]


def _flange_bolts(F, L, design, der, avoid, z_base):
    """Bolts across the segment cuts, in the frame of a mould (F): horizontal, at mid-height between the base
    plane z_base and the back of the mould, through the flange on the near side into a Ruthex insert set from the
    joint face into the flange on the far side, at most s_b apart, where the back of the mould beside both flanges
    leaves room for the head, off the crossing flanges and off avoid (plan).  [(head point, joint point, axis)]
    in the frame."""
    from shapely.geometry import Point
    xs, ys, top = F.top
    t_fl, r_s, h_f = design.t_flange, der["r_s"], design.h_formwork
    x1, y1 = L["X"] + design.w_f, L["Y"] + design.w_f
    out = []
    for axis in ("x", "y"):
        others = _cut_lines(L, "y" if axis == "x" else "x") + ([-y1, y1] if axis == "x" else [-x1, x1])
        lim = y1 if axis == "x" else x1
        for c in _cut_lines(L, axis):
            good = []
            for s_ in np.arange(-lim + 1.0, lim - 1.0, 2.0):
                if min(abs(s_ - o) for o in others) < t_fl + r_s + 2.0:
                    continue
                backs = []
                for sg in (1, -1):
                    a0, a1 = sorted((c + sg * t_fl, c + sg * (t_fl + 2 * r_s + 2.0)))
                    if axis == "x":
                        T = top[np.ix_((ys >= s_ - r_s) & (ys <= s_ + r_s), (xs >= a0) & (xs <= a1))]
                    else:
                        T = top[np.ix_((ys >= a0) & (ys <= a1), (xs >= s_ - r_s) & (xs <= s_ + r_s))]
                    if T.size == 0 or not np.all(np.isfinite(T)):
                        backs = None
                        break
                    backs.append(float(T.min()) - h_f)
                if backs is None or min(backs) - z_base < 2 * r_s + 4.0:
                    continue
                xy = (c, s_) if axis == "x" else (s_, c)
                if not avoid.intersects(Point(*xy).buffer(r_s + t_fl)):
                    good.append((s_, 0.5 * (z_base + min(backs))))
            keep = _thin([g[0] for g in good], design.s_b)
            for s_, z in [g for g in good if g[0] in keep]:
                sg = -1.0 if c >= 0 else 1.0                       # the head on the side of the middle
                e = np.array([1.0, 0.0, 0.0]) if axis == "x" else np.array([0.0, 1.0, 0.0])
                joint = np.array([c, s_, z]) if axis == "x" else np.array([s_, c, z])
                out.append((joint + sg * t_fl * e, joint, -sg * e))
    return out


def _touches(M, mesh, tol=0.05):
    """A vertex of the manifold M lies within tol of the closed mesh (a face of M on the cast has its corners on it)."""
    import trimesh
    V = np.asarray(M.to_mesh64().vert_properties)[:, :3]
    return bool(trimesh.proximity.closest_point(mesh, V)[1].min() < tol)


def _mirror_bolts(bolts):
    """The bolts (head, joint, axis) of the UR quarter (joint x, y >= 0) mirrored into the four quarters, a bolt
    across a mirror cut once: the formwork is the same in every quarter, as the half printed mirrored is."""
    out, seen = [], set()
    for h, j, e in bolts:
        if j[0] < -1e-6 or j[1] < -1e-6:
            continue
        for sx, sy in QUARTERS.values():
            m = np.array([sx, sy, 1.0])
            key = tuple(np.round(j * m, 4))
            if key in seen:
                continue
            seen.add(key)
            out.append((h * m, j * m, e * m))
    return out


@dataclass
class Formwork:
    """Every part of the formwork of one module, in the module frame, with the data of their construction."""
    design: FormworkDesign
    der: dict
    layout: dict
    cast: object                       # the cast module (trimesh), openings included
    cast_solid: object                 # the same as a manifold, for the checks
    parts: dict                        # name -> dict(kind, quarter, solid (manifold), mesh (trimesh))
    bolts: list                        # dict(kind, ...) of every bolt and screw
    z_b: float = 0.0
    z_t: float = 0.0
    leaks: list = None

    def of(self, kind):
        return {k: v for k, v in self.parts.items() if v["kind"] == kind}


def build(wb, design=FormworkDesign(), step=2.0, verbose=False):
    """Every part of the formwork of the TMSEB of wb.  The lower and the upper mould are built as the same
    construction, the upper one in the frame of the module turned upside down (z -> -z)."""
    import time
    from shapely.geometry import box as sbox, Point
    t0 = time.time()

    def log(msg):
        if verbose:
            print(f"{time.time() - t0:6.1f} s  {msg}")

    wb._catalogue_ensure(design.cast)
    der = derived(design, wb)
    L = layout(wb, design)
    log("layout")
    Xo, Yo, w_f, h_f = L["X"], L["Y"], design.w_f, design.h_formwork
    outer = (-Xo - w_f, -Yo - w_f, Xo + w_f, Yo + w_f)
    z_far = 1000.0
    regions_lo = [(_mirror_polygon(L["region"], sx, sy), _mirror_plane(L["split_lo"], sx, sy)) for sx, sy in QUARTERS.values()]
    regions_up = [(_mirror_polygon(L["region"], sx, sy), _mirror_plane(L["split_up"], sx, sy)) for sx, sy in QUARTERS.values()]
    keep_q = L["plate_plan"].union(L["guides"])
    from shapely.ops import unary_union
    keep = unary_union([_mirror_polygon(keep_q, sx, sy) for sx, sy in QUARTERS.values()])

    # side parts and their bolts (normal to the face, into inserts in the lower shell)
    sp = side_parts(L, design)
    r_h, r_s, l_ins = der["d_hole"] / 2, der["r_s"], der["l_ins"]
    part_ur, path_ur, bars_ur, cuts_ur, clamps_ur, z_range = _slit_system(L, design, der, wb)
    guides_all = unary_union([_mirror_polygon(L["guides"], sx, sy) for sx, sy in QUARTERS.values()])
    sb_ur = _side_bolts(L, design, der, sp, guides_all, avoid=_union([path_ur] + bars_ur))
    parts, side_bolts = {}, []
    for q, (sx, sy) in QUARTERS.items():
        mq = np.array([sx, sy, 1.0])
        for key, d in sp.items():
            bl = [dict(g, q=g["q"] * mq, a=g["a"] * mq) for g in sb_ur[key]]
            side_bolts += bl
            nrm = np.array([sx, 0.0, 0.0]) if d["axis"] == "x" else np.array([0.0, sy, 0.0])
            parts[f"side_{q}_{key}"] = dict(kind="side", quarter=q, solid=_mirror(d["solid"], sx, sy), bolts=bl,
                                            normal=nrm, key=key)
    log("side parts")

    # the moulds: the nominal module and the side parts, the upper mould with the layer of the tolerance dz
    Ms, Mn = L["solid"], L["nominal"]
    M_ext = _union([Mn] + band_solids(L, design))
    guides = []
    for p0, p1 in L["axes"]:
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        guides.append((np.asarray(p0, float), d if d[2] > 0 else -d))
    F_lo = _frame_mould("lower", M_ext, regions_lo, L, design, der, outer, z_far, [], guides, [], step, cast=Mn)
    log("lower mould")
    F_up = _frame_mould("upper", _flip_z(M_ext), [(R, _flip_plane(P)) for R, P in regions_up], L, design, der, outer,
                        z_far, [], [(p0 * np.array([1, 1, -1.0]), d * np.array([1, 1, -1.0])) for p0, d in guides],
                        [], step, flip=True, cast=_flip_z(Mn))
    layer = dz_layer(wb, design)
    outside = _minus(F_lo.block_full, [Mn])                       # under the face of a thick module the band went
    if _overlap(layer, outside) > 1.0:                            # through the slot wall into the lower mold (h
        layer = _minus(layer, [outside])                          # long); the block itself reaches 1 mm into the
                                                                  # module beside the notch, where the layer stays
    log("upper mould")

    # the slit parts through both moulds, held by the clamp bars of the upper mould
    slits, paths, bars, clamp_cuts = {}, [], [], []
    for q, (sx, sy) in QUARTERS.items():
        slits[q] = _mirror(part_ur, sx, sy)
        paths.append(_mirror(path_ur, sx, sy))
        bars += [_mirror(B, sx, sy) for B in bars_ur]
        clamp_cuts += [_mirror(C, sx, sy) for C in cuts_ur]
    z_bars = max(B.bounding_box()[5] for B in bars if not B.is_empty())
    log("slit parts")

    # flanges at the segment cuts, from the contact face down to the base plane (lower) and up to the top plane
    # z_top (upper), bolted across the cuts at mid-height into inserts
    z_t = max(design.z_top, -F_up.z_b)
    bands = _flange_bands(L, design)
    avoid = unary_union([_mirror_polygon(L["plate_plan"].union(L["guides"]), sx, sy) for sx, sy in QUARTERS.values()])
    z_lo_top = L["z_max"] + design.h_formwork + 1.0               # the moulds stay within the heights of the
    z_up_bot = L["z_min"] - design.h_formwork - 1.0               # module (no sheet of the blocks comes along)
    upper_block = _flip_z(F_up.block_full)
    fl_lo = _prism(bands.union(_leg_bands(L, design)), F_lo.z_b, z_lo_top) ^ F_lo.block_full
    fl_up = _prism(bands, z_up_bot, z_t) ^ upper_block
    flip = np.array([1.0, 1.0, -1.0])
    fb_lo = _mirror_bolts(_flange_bolts(F_lo, L, design, der, avoid, F_lo.z_b))
    fb_up = _mirror_bolts([(h * flip, j * flip, e * flip) for h, j, e in _flange_bolts(F_up, L, design, der, avoid, -z_t)])

    def bolt_cuts(head, joint, e, far):
        """clearance hole from the head through the near part and `far` into the far one, the bore of the insert
        set from the joint face, and room for the head; across a mirror cut (x = 0, y = 0) a through bolt with a
        nut instead: the clearance hole through both flanges and room for the head and for the nut, the same on
        both sides, so that the half printed mirrored fits."""
        room = 2 * r_s + 2.0
        if abs(joint[0]) < 1e-6 and abs(e[0]) > 0.5 or abs(joint[1]) < 1e-6 and abs(e[1]) > 0.5:
            nut = 2 * joint - head
            return [_cylinder(head - 1.0 * e, nut + 1.0 * e, r_h, 24), _cylinder(head, head - room * e, r_s, 32),
                    _cylinder(nut, nut + room * e, r_s, 32)]
        return [_cylinder(head - 1.0 * e, joint + far * e, r_h, 24),
                _cylinder(joint - 0.5 * e, joint + l_ins * e, der["d_ins"] / 2, 24),
                _cylinder(head, head - room * e, r_s, 32)]

    cut_lo = [C for C in F_lo.cuts]
    cut_up = [_flip_z(C) for C in F_up.cuts] + clamp_cuts
    for h, j, e in fb_lo:
        cut_lo += bolt_cuts(h, j, e, design.t_flange)
    for h, j, e in fb_up:
        cut_up += bolt_cuts(h, j, e, design.t_flange)
    side_cuts = []
    for g in side_bolts:
        q, a_ = g["q"], g["a"]
        cut_lo += [_cylinder(q + (g["s_lo"] - 1.0) * a_, q + (g["s_bot"] + 1.0) * a_, r_h, 24),
                   _cylinder(q + (g["s_bot"] + 0.5) * a_, q + (g["s_bot"] - l_ins) * a_, der["d_ins"] / 2, 24)]
        cut_up += [_cylinder(q - 1.0 * a_, q + (g["s_back"] + 1.0) * a_, r_h, 24),
                   _cylinder(q + g["s_back"] * a_, q + (g["s_back"] + 40.0) * a_, r_s, 32)]
        side_cuts.append(_cylinder(q + (g["s_bot"] - 1.0) * a_, q + (g["s_back"] - h_f * a_[2] + 1.0) * a_, r_h, 24))
    shell_lo, shell_up = F_lo.solid, _flip_z(F_up.solid)
    wz = _wedge_zone(L, design, wb, over=F_lo.over)       # beside the end of the slot the molds meet on the wedge
    if wz is not None:
        w_up, w_lo, w_zone, w_below, w_before, L["wedge"] = wz
        zones = [_mirror(w_zone, sx, sy) for sx, sy in QUARTERS.values()]
        zones_lo = zones + ([_mirror(w_below, sx, sy) for sx, sy in QUARTERS.values()] if w_below is not None else [])
        shell_lo = _union([_minus(shell_lo, zones_lo)] + [_mirror(w_lo, sx, sy) for sx, sy in QUARTERS.values()])
        shell_up = _union([_minus(shell_up, zones)] + [_mirror(w_up, sx, sy) for sx, sy in QUARTERS.values()])
        # a flange at a cut through the zone is its mould's block there only (a long module, h thick: the upper
        # flange went through the lower block)
        if any(_overlap(fl, z) > 1.0 for fl in (fl_lo, fl_up) for z in zones):
            ws_lo = _union([_mirror(w_lo, sx, sy) for sx, sy in QUARTERS.values()])
            ws_up = _union([_mirror(w_up, sx, sy) for sx, sy in QUARTERS.values()])
            fl_lo = _union([_minus(fl_lo, zones_lo), fl_lo ^ ws_lo])
            fl_up = _union([_minus(fl_up, zones), fl_up ^ ws_up])
        if w_before is not None:                          # over the module before the wedge: the upper block,
            fill = _clean(_minus(w_before ^ _flip_z(F_up.block_full), [L["nominal"]]))   # filled to the backs
            if _overlap(fill, w_lo) > 1.0:                # its 0.5 into the wedge stays out of the lower block (a
                fill = _clean(_minus(fill, [w_lo]))       # long: the band reached under the plane of the wedge)
            shell_up = _union([shell_up] + [_mirror(fill, sx, sy) for sx, sy in QUARTERS.values()])
        # in the 0.5 the zone leaves inside the fold and the start of the wedge, so that the blocks overlap the
        # shells: a shell goes where the block of the other mold lies (a long: the upper shell in the lower block)
        # and, off the cast, where neither block lies (where the notch reaches past the fold it left a wall 0.5
        # thick along the plate of the slit part, c short, a long; on the cast it is the face of the mold there)
        info, S_ = L["wedge"], L["slab"]
        exact = _halfspace(_box([info["x_f"], info["y_w"], -500.0], [L["X"] + w_f + 1.0, L["Y"] + w_f + 1.0, 500.0]),
                           S_["n"], S_["d_hi"])
        free, near = _minus(exact, [w_zone, w_up, w_lo]), None
        for own, other in (("lo", w_up), ("up", w_lo)):
            sh = shell_lo if own == "lo" else shell_up
            if _overlap(sh, free) + _overlap(sh, other) <= 1.0:      # the UR quarter tells, the others are mirrors
                continue
            if near is None:                              # the cast and 1 mm around it, about the band
                Mq = Ms ^ _box([info["x_f"] - 3.0, info["y_w"] - 3.0, -500.0], [L["X"] + w_f + 2.0, L["Y"] + w_f + 2.0, 500.0])
                near = _union([Mq] + [Mq.translate(list(1.0 * d_)) for d_ in _layer_dirs()])
            band = _union([_minus(free, [near]), other])
            sh = _minus(sh, [_mirror(band, sx, sy) for sx, sy in QUARTERS.values()])   # cleaned with the molds
            shell_lo, shell_up = (sh, shell_up) if own == "lo" else (shell_lo, sh)
    lower = _clean(_minus(_union([shell_lo, fl_lo]), paths + cut_lo + [Ms]))         # never in the concrete
    upper = _clean(_minus(_union([shell_up, layer, fl_up] + bars), paths + cut_up + [Ms]))
    for name in [k for k, d in parts.items() if d["kind"] == "side" and d["quarter"] == "UR"]:
        d = parts[name]                                   # the UR quarter, mirrored into the others (as the molds)
        comps = [c for c in _clean(_minus(d["solid"], side_cuts + paths + [Ms])).decompose()
                 if c.volume() > 200.0]                   # no sliver the path of a slit part leaves (WB 1.0: 7 x 1 mm)
        pieces = [(name, comps[0], d["bolts"])] if len(comps) == 1 else []
        for k, c in enumerate(sorted(comps, key=lambda c: c.bounding_box()[0]) if len(comps) > 1 else []):
            lo, hi = np.asarray(c.bounding_box()[:2]), np.asarray(c.bounding_box()[3:5])
            bl = [g for g in d["bolts"] if np.all(lo - 1 <= g["q"][:2]) and np.all(g["q"][:2] <= hi + 1)]
            pieces.append((name + "abcdefgh"[k], c, bl))  # the path of a slit part cuts it in pieces
        for q, (sx, sy) in QUARTERS.items():
            d_q = parts.pop(name.replace("_UR_", f"_{q}_"))
            m = np.array([sx, sy, 1.0])
            for nm, c, bl in pieces:
                parts[nm.replace("_UR_", f"_{q}_")] = dict(d_q, solid=_mirror(c, sx, sy),
                                                           bolts=[dict(g, q=g["q"] * m, a=g["a"] * m) for g in bl])
    # every mould on its side: the upper mould lifts first, then the side parts, then the cast module off the lower
    # mould, so nothing of the upper mould may lie under a side part or under the module, and nothing of the lower
    # mould over them.  What does goes to the other mould, carried 0.1 into it (on a face they only touch, the
    # Boolean keeps them apart): the pocket under the nose of a side part where the molds meet at the plate of the
    # slit part (a short a), the lower block of the wedge over the strip (a long a), blocks of the notch over the
    # module (gamma near flat).  Over and under the module less the module itself, which holds the layer dz
    def move(src, dst, region, dz):
        """src less the pieces of region thicker than 0.02 mm and over 1 mm3 in it, and dst with them.  Only in a
        box around each piece: where the walls of region lie on faces of src (beside every side part) the whole
        Boolean left sheets that ran decompose out of memory (a long)."""
        T = src ^ region
        real = [b for v, a, b in _components(T) if v > max(1.0, 0.01 * a)]   # 0.02 thick: a wedge of a facet
                                                                              # nearly vertical (VI, a = b = 200)
        if not real:
            return src, dst
        local = region ^ _union([_box(np.asarray(b[:3]) - 0.5, np.asarray(b[3:]) + 0.5) for b in real])
        trap = src ^ local                                # carried dz into dst within local only, where nothing of
        fused = trap.translate([0.0, 0.0, dz]) ^ local    # src is left (past an inclined joint it went into src)
        return _minus(src, [local]), _minus(_union([dst, trap, fused]), paths + [Ms])

    sides = [d["solid"] for d in parts.values() if d["kind"] == "side"]
    upper, lower = move(upper, lower, _union([_sweep(S_, False, z_far) for S_ in sides]), -0.1)
    lower, upper = move(lower, upper, _union([_sweep(S_, True, z_far) for S_ in sides]), 0.1)
    lower, upper = move(lower, upper, _minus(F_lo.over, [Mn]), 0.1)
    upper, lower = move(upper, lower, _minus(_flip_z(F_up.over), [Mn]), -0.1)
    log("flanges")

    # segments of the two moulds: those of the UR quarter, mirrored into the others (the module and every rule of
    # the formwork are symmetric about x = 0 and y = 0, the half y > 0 is printed and printed again mirrored, so
    # the other quarters are what the UR quarter is, whatever a Boolean of the whole formwork left there)
    cast_mesh = to_trimesh(Ms)
    xs_c = sorted(set([0.0, outer[2]] + [c for c in L["cuts_x"]]))
    ys_c = sorted(set([0.0, outer[3]] + [c for c in L["cuts_y"]]))
    for kind, S, zb, zt in (("lower", lower, F_lo.z_b - 1, z_lo_top), ("upper", upper, z_up_bot, max(z_t, z_bars) + 1)):
        for xa, xb in zip(xs_c[:-1], xs_c[1:]):
            for ya, yb in zip(ys_c[:-1], ys_c[1:]):
                seg = (S ^ _box([xa, ya, zb], [xb, yb, zt])) - Ms            # decomposed once, below
                if seg.is_empty():
                    continue
                comps = sorted([c for c in seg.decompose() if c.volume() > 50.0], key=lambda c: -c.volume())
                thin_ = [c for c in comps[1:] if 2 * c.volume() / c.surface_area() < 1.0   # a wall under 1 mm the
                         or c.volume() < 20000.0 and not _touches(c, cast_mesh)]         # Booleans leave, unprintable,
                comps = [c for c in comps if not any(c is t_ for t_ in thin_)]           # or a chip off the cavity
                row = 1 + sum(1 for c in L["cuts_y"] if 0.5 * (ya + yb) > c)
                col = 1 + sum(1 for c in L["cuts_x"] if 0.5 * (xa + xb) > c)
                for q, (sx, sy) in QUARTERS.items():
                    name = f"{kind}_{q}_{row}" if not L["cuts_x"] else f"{kind}_{q}_{col}{row}"
                    for k, c in enumerate(comps):              # a piece apart from the segment is a part of its own
                        parts[name + ("" if k == 0 else "abcdefgh"[k])] = dict(kind=kind, quarter=q,
                                                                                solid=c if q == "UR" else _mirror(c, sx, sy))
                name = f"{kind}_UR_{row}" if not L["cuts_x"] else f"{kind}_UR_{col}{row}"
                if len(comps) > 1:
                    L.setdefault("piece_notes", []).append(
                        f"{name} falls apart in {len(comps)} pieces ({', '.join(f'{c.volume() / 1e3:.1f}' for c in comps)} cm3)")
                if thin_:
                    L.setdefault("piece_notes", []).append(
                        f"{name}: {len(thin_)} piece(s) under 1 mm thick or off the cast left out "
                        f"({sum(c.volume() for c in thin_):.0f} mm3)")
    S_ = L["slab"]
    for q, (sx, sy) in QUARTERS.items():
        t_q = S_["t"] * np.array([sx, sy, 1.0])
        parts[f"slit_{q}"] = dict(kind="slit", quarter=q, solid=slits[q], pull=t_q, normal=np.array([0.0, sy, 0.0]),
                                  plate=S_["n"] * np.array([sx, sy, 1.0]))
    log("segments")

    # bolt list
    l_i = design.insert[1]
    bolts = []
    for g in side_bolts:
        q, a_ = g["q"], g["a"]
        bolts.append(dict(kind="side", x=float(q[0]), y=float(q[1]), p0=q + g["s_back"] * a_, p1=q + g["s_bot"] * a_,
                          a=a_, length=g["s_back"] - g["s_bot"] + l_i))
    for h, j, e in fb_lo + fb_up:
        through = abs(j[0]) < 1e-6 and abs(e[0]) > 0.5 or abs(j[1]) < 1e-6 and abs(e[1]) > 0.5
        bolts.append(dict(kind="flange", p0=h, p1=j, a=e, nut=through,           # p1 on the joint face, the nut
                          length=2 * design.t_flange + 5.0 if through else design.t_flange + l_i))   # at 2 p1 - p0
    for q, (sx, sy) in QUARTERS.items():
        m = np.array([sx, sy, 1.0])
        for c in clamps_ur:
            bolts.append(dict(kind="clamp", p=c["p"] * m, a=c["a"] * m, length=c["length"], quarter=q))
    for name, d in parts.items():
        d["mesh"] = to_trimesh(d["solid"])
    cast_solid = module_solid(wb, design, openings=True)
    cast = to_trimesh(cast_solid)
    L["slit_z"] = z_range
    log("meshes")
    return Formwork(design=design, der=der, layout=L, cast=cast, cast_solid=cast_solid, parts=parts, bolts=bolts,
                    z_b=F_lo.z_b, z_t=max(z_t, z_bars))


# ── checks ───────────────────────────────────────────────────────────────────

def _group(F, kinds):
    return _union([d["solid"] for d in F.parts.values() if d["kind"] in kinds])


def _overlap(A, B, eps=1e-4, thin=0.1):
    """Volume of A and B together, as the closure check counts a leak: the pieces of the intersection thicker than
    `thin` on average (volume over half the surface), so not the sheets that two Boolean paths leave between faces
    that coincide (some come out inside out, -100 mm3 over 3900 mm2 for the slit part of WB 1.0), and the smallest
    over B as it is and shifted by eps (a Boolean that goes wrong on coinciding faces once gave 17000 mm3 for 0)."""
    def real(M):
        return sum(v for v, a, _ in _components(M) if v > max(1e-3, thin * a / 2))
    best = real(A ^ B)
    for e in ((eps, eps, eps), (0.0, 0.0, eps)):           # only a result that matters is looked at again
        if best < 0.5:
            break
        best = min(best, real(A ^ B.translate(list(e))))
    return best


def demould_check(F, distances=(0.2, 1.0, 5.0, 20.0, 100.0, 300.0)):
    """Rows of the demoulding.  Step 0 slides every slit part along its own plane (pull t, 30 deg off z), the
    other steps move a group of parts along +z; each moves by every distance and its overlap with the parts
    still in place is measured pair by pair (a union of touching parts first would add the slivers of its own
    Boolean).  Only the parts of the quarter UR move: the formwork of every quarter is its mirror image, so every
    pair of parts is the mirror image of a pair with a part of UR.  A step passes when no overlap exceeds 1 mm3
    (the Boolean engine leaves slivers of 1e-3 mm3 on faces that slide along each other)."""
    items = {k: (d["kind"], d["solid"], d["mesh"].bounds) for k, d in F.parts.items()}
    items["cast"] = ("cast", F.cast_solid, F.cast.bounds)

    def worst(moving, staying, pull):
        w = 0.0
        for s_ in distances:
            for k in moving:
                _, A, ba = items[k]
                d = s_ * np.asarray(pull(k), float)
                lo, hi = ba[0] + d, ba[1] + d
                A_ = A.translate(list(d))
                tot = 0.0
                for j in staying:
                    _, B, bb = items[j]
                    if np.any(hi < bb[0] - 1e-6) or np.any(bb[1] < lo - 1e-6):
                        continue
                    tot += _overlap(A_, B)
                w = max(w, tot)
        return w

    kinds = lambda *ks: [k for k, v in items.items() if v[0] in ks]
    ur = lambda ks: [k for k in ks if k == "cast" or F.parts[k]["quarter"] == "UR"]   # the others are its mirror
    rows = []                                                                         # images, pair for pair
    w = worst(ur(kinds("slit")), kinds("cast", "upper", "side", "lower"), lambda k: F.parts[k]["pull"])
    rows.append({"step": "0", "moves": "slit parts, in their planes (30 deg off z)",
                 "largest overlap [mm3]": round(w, 3), "free": w < 1.0})
    up = lambda k: (0.0, 0.0, 1.0)
    for k, name, mov, stay in (("1", "upper mould, along +z", ("upper",), ("cast", "side", "lower")),
                               ("2", "side parts, along +z", ("side",), ("cast", "lower")),
                               ("3", "cast module, along +z", ("cast",), ("lower",))):
        w = worst(ur(kinds(*mov)), kinds(*stay), up)
        rows.append({"step": k, "moves": name, "largest overlap [mm3]": round(w, 3), "free": w < 1.0})
    return rows


def overlap_check(F):
    """Overlap of the groups of parts with each other and with the cast module in the closed formwork [mm3], summed
    over the pairs of single parts (a union of the touching segments of a mould first would add the slivers of
    its own Boolean)."""
    label = {"upper": "upper mould", "slit": "slit parts", "side": "side parts", "lower": "lower mould"}
    items = [(label[d["kind"]], d["solid"], d["mesh"].bounds, d["quarter"] == "UR") for d in F.parts.values()]
    items.append(("cast module", F.cast_solid, F.cast.bounds, False))
    names = list(label.values()) + ["cast module"]
    total = {}
    for i, (ga, A, ba, ua) in enumerate(items):
        for gb, B, bb, ub in items[i + 1:]:
            if ga == gb or not (ua or ub) or np.any(ba[1] < bb[0] - 1e-6) or np.any(bb[1] < ba[0] - 1e-6):
                continue                                  # the pairs with a part of UR (the others are mirrors)
            key = tuple(sorted((names.index(ga), names.index(gb))))
            total[key] = total.get(key, 0.0) + _overlap(A, B)
    return [{"part": names[i], "against": names[j], "overlap [mm3]": round(total.get((i, j), 0.0), 3)}
            for i in range(len(names)) for j in range(i + 1, len(names))]


def _layer_dirs(n=14, seed=7):
    """n unit directions spread over the sphere (Fibonacci) and turned at random: generic, so that no face of the
    module lies in the plane it is moved in (along x, y and z every horizontal and vertical face was copied onto
    its own plane, and the union of those copies went wrong)."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / n)
    th = math.pi * (1.0 + 5 ** 0.5) * k
    D = np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
    q = np.random.default_rng(seed).normal(size=(3, 3))
    Q, _ = np.linalg.qr(q)
    return D @ Q.T


def closure_check(F, offset=0.3, inner=0.1, thin=0.05):
    """Leak volume of the closed formwork [mm3], in the quarter UR (the others are its mirror images): the layer
    that the cast module sweeps when it moves by `offset`
    along 14 generic directions (_layer_dirs) beyond the layer it sweeps moving by `inner`, so the shell from about
    `inner` to `offset` off its faces, less every part of the formwork and less the bolt openings (formed by the
    placeholders).  0 means that the formwork closes the cavity.  Regions
    thinner than `thin` on average (volume over half the surface) are the sheets that two Boolean paths leave
    between faces that coincide, and regions under 1 mm3 the specks they leave where such faces meet (the real
    gaps found were 10 mm3 and more per region); both are reported apart."""
    out = []
    cast = F.cast_solid ^ _box([-2.0, -2.0, -2000.0], [2000.0, 2000.0, 2000.0])   # the quarter UR (the others are its
    dirs = _layer_dirs()                                                          # mirror images), 2 mm more
    grow = lambda r: _union([cast] + [cast.translate(list(r * d)) for d in dirs])
    layer = _minus(grow(offset), [grow(inner)])           # the shell `inner` to `offset` off the cast, so that no face
                                                          # of the moulds (they touch the cast) lies in it
    holes_ = []
    for p0, p1 in F.layout["axes"]:
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        holes_.append(_cylinder(p0 - 60 * d, p1 + 60 * d, F.der["d_open"] / 2 + 0.5))
    for q, (sx, sy) in [("UR", QUARTERS["UR"])]:
        box = _box([min(0, 2000 * sx), min(0, 2000 * sy), -2000], [max(0, 2000 * sx), max(0, 2000 * sy), 2000])
        layer_q = layer ^ box
        lo, hi = np.array(layer_q.bounding_box()[:3]), np.array(layer_q.bounding_box()[3:])
        near = [d["solid"] for d in F.parts.values()
                if np.all(d["mesh"].bounds[0] <= hi + 1) and np.all(d["mesh"].bounds[1] >= lo - 1)]
        for M in holes_ + near:                               # one part after the other (memory)
            layer_q = layer_q - M
            layer_q.num_tri()
        out.append(layer_q)
    real = [c for L_ in out for c in _components(L_) if c[0] > max(1.0, thin * c[1] / 2)]
    total = sum(volume(L_) for L_ in out)
    F.leaks = [(round(v, 3), round(2 * v / a, 4), np.round(b, 1)) for v, a, b in real]
    return {"layer [mm3]": round(volume(layer), 1), "leak [mm3]": round(sum(c[0] for c in real), 3),
            "leak regions": len(real), "numerical sheets [mm3]": round(total - sum(c[0] for c in real), 3)}


def _components(M):
    """[(volume, surface area, bounding box)] of the connected components of M, from its mesh
    (Manifold.decompose is slow on many small sheets)."""
    import trimesh
    t = to_trimesh(M) if not M.is_empty() else None
    if t is None or len(t.faces) == 0:
        return []
    lab = trimesh.graph.connected_component_labels(t.face_adjacency, node_count=len(t.faces))
    T = t.triangles
    v6 = np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2]))
    out = []
    for k in range(lab.max() + 1):
        s = lab == k
        Q = T[s].reshape(-1, 3)
        out.append((float(v6[s].sum() / 6), float(t.area_faces[s].sum()), np.r_[Q.min(axis=0), Q.max(axis=0)]))
    return out


def _frozen(M):
    """M evaluated into a leaf (drops the tree of lazy Boolean operations behind it)."""
    return m3.Manifold(M.to_mesh64()) if not M.is_empty() else M


def _fits(ext, bed):
    """The extents (x, y, z) of a part on the bed fit the build volume bed = (x, y, z), the plan turned either way."""
    a, b = sorted(ext[:2])
    return a <= min(bed[:2]) and b <= max(bed[:2]) and ext[2] <= bed[2]


def print_pose(d, bed=None):
    """4x4 transform of a part into its print orientation, on the bed z = 0: both moulds with the contact face up,
    side parts on their outer face, slit parts on their outer face or, if they do not fit the build volume bed
    standing so (a long slot), on the face of their plate (flat, the clamp holes nearly vertical).  The plan is
    turned to its smallest bounding rectangle and, if that does not fit the bed, on by the smallest whole degree
    that makes it fit (across the bed)."""
    import trimesh
    m = d["mesh"]
    kind = d["kind"]
    if kind == "upper":
        Rs = [np.diag([1.0, -1.0, -1.0, 1.0])]
    elif kind in ("side", "slit"):
        Rs = [trimesh.geometry.align_vectors(d["normal"], [0.0, 0.0, -1.0])]
        if kind == "slit" and "plate" in d:
            Rs += [trimesh.geometry.align_vectors(s_ * d["plate"], [0.0, 0.0, -1.0]) for s_ in (1.0, -1.0)]
    else:
        Rs = [np.eye(4)]
    for k, R in enumerate(Rs):
        V = trimesh.transform_points(m.vertices, R)
        T, ext = trimesh.bounds.oriented_bounds_2D(V[:, :2])
        T3 = np.eye(4)
        T3[:2, :2], T3[:2, 3] = T[:2, :2], T[:2, 2]
        M = T3 @ R
        V = trimesh.transform_points(m.vertices, M)
        if bed is not None and not _fits(np.ptp(V, axis=0), bed):
            for th in np.radians(np.arange(1.0, 90.0, 1.0)):     # a long part may fit across the bed
                Rz = trimesh.transformations.rotation_matrix(th, [0.0, 0.0, 1.0])
                if _fits(np.ptp(trimesh.transform_points(V, Rz), axis=0), bed):
                    M = Rz @ M
                    V = trimesh.transform_points(m.vertices, M)
                    break
        M[:3, 3] -= V.min(axis=0)
        if bed is None or _fits(np.ptp(V, axis=0), bed) or k == len(Rs) - 1:
            return M


def part_table(F, bridge=0.999):
    """One row per part: print size, fit on the bed, volume, PLA mass of the solid, and the faces that look down
    at the bed in the print orientation (bridges: horizontal, overhangs: flatter than a_p)."""
    import pandas as pd
    import trimesh
    a_p = F.der["a_p"]
    rows = []
    for name, d in F.parts.items():
        M = print_pose(d, F.design.bed)
        m = d["mesh"].copy().apply_transform(M)
        ext = m.extents
        n = m.face_normals
        on_bed = m.triangles[:, :, 2].max(axis=1) < 0.05
        down = ~on_bed & (n[:, 2] < -math.cos(math.radians(a_p)))
        br = down & (n[:, 2] < -bridge)
        rows.append({"part": name, "kind": d["kind"], "print size [mm]": " x ".join(f"{v:.0f}" for v in ext),
                     "fits": _fits(ext, F.design.bed),
                     "volume [cm3]": round(m.volume / 1000, 1), "PLA [g]": round(m.volume * RHO_PLA, 0),
                     "bridges [cm2]": round(m.area_faces[br].sum() / 100, 1),
                     "overhangs [cm2]": round(m.area_faces[down & ~br].sum() / 100, 1),
                     "watertight": bool(m.is_watertight), "pieces": int(m.body_count)})
    return pd.DataFrame(rows).set_index("part")


def _stock(L):
    for s in BOLT_LENGTHS:
        if s >= L - 1e-6:
            return s
    return None


def bolt_table(F):
    """Bolts with the length they need, an M5 bolt into a Ruthex insert (RX-M5Sx5.8) or, across the mirror cuts
    x = 0 and y = 0, with a nut: the side bolts from the back of the upper shell through the side part into the
    lower shell, the bolts through the flange on the near side of a segment cut into the far one (through both
    with a nut at the mirror cuts), the clamp bolts through bar and slit part into the other bar, and the
    placeholders from the back of the upper shell through the module to 10 mm past the back of the lower shell."""
    import pandas as pd
    d, washer = F.design.d_bolt, 1.0
    use = dict(side="side parts", flange="flanges of the segment cuts", clamp="clamp bars and slit parts")
    rows = [(("M%g ISO 4762 + 2 washers + nut ISO 4032" if b.get("nut") else "M%g ISO 4762 + washer + Ruthex insert") % d,
             use[b["kind"]] + (" (mirror cuts x = 0, y = 0)" if b.get("nut") else ""),
             b["length"] + (2 * washer if b.get("nut") else washer)) for b in F.bolts]
    for p0, p1 in F.layout["axes"]:
        dd = (p1 - p0) / np.linalg.norm(p1 - p0)
        dd = dd if dd[2] > 0 else -dd
        h_f = F.design.h_formwork
        rows.append(("M%g ISO 4017, placeholder" % F.der["d_open"], "bolt openings",
                     float(np.linalg.norm(p1 - p0)) + 2 * h_f / dd[2] + 10.0))
    df = pd.DataFrame(rows, columns=["item", "use", "length needed [mm]"])
    df["stock length [mm]"] = [_stock(v) for v in df["length needed [mm]"]]
    out = (df.groupby(["item", "use", "stock length [mm]"]).agg(count=("length needed [mm]", "size"),
           longest_needed=("length needed [mm]", "max")).round(1).reset_index())
    n_ins = sum(1 for b in F.bolts if not b.get("nut"))
    return pd.concat([out, pd.DataFrame([{"item": "Ruthex RX-M5Sx5.8 (M5, 5.8 long, bore %g)" % F.design.insert[0],
                                          "use": "one per M5 bolt without a nut", "stock length [mm]": None,
                                          "count": n_ins, "longest_needed": None}])], ignore_index=True)


# ── export ───────────────────────────────────────────────────────────────────

def export_stl(F, folder, assembled=False, quarters=("UR", "UL")):
    """One STL per part of the quarters given in its print orientation on the bed (print_pose) and the cast module
    beside them, with assembled=True also the assembled formwork (GLB with the colours of the parts, about 50 MB).
    The module is symmetric about y = 0, so the parts of LR and LL are those of UR and UL mirrored: the half y > 0
    is printed twice, once mirrored (the slicer mirrors).  Returns the list of written files."""
    import trimesh
    folder = Path(folder)
    (folder / "print").mkdir(parents=True, exist_ok=True)
    for old in (folder / "print").glob("*.stl"):          # no file of a part another formwork had
        old.unlink()
    out = []
    for name, d in F.parts.items():
        if d.get("quarter") not in quarters:
            continue
        m = d["mesh"].copy().apply_transform(print_pose(d, F.design.bed))
        if not m.is_watertight:
            raise ValueError(f"{name} is not watertight")
        path = folder / "print" / f"{name}.stl"
        m.export(path)
        out.append(path)
    F.cast.export(folder / "cast_module.stl")
    out.append(folder / "cast_module.stl")
    if not assembled:
        return out
    scene = trimesh.Scene()
    for name, d in F.parts.items():
        m = d["mesh"].copy()
        m.visual.face_colors = (np.r_[COLOUR[d["kind"]], 1.0] * 255).astype(np.uint8)
        scene.add_geometry(m, node_name=name)
    c = F.cast.copy()
    c.visual.face_colors = (np.r_[COLOUR["concrete"], 1.0] * 255).astype(np.uint8)
    scene.add_geometry(c, node_name="cast_module")
    scene.export(folder / "formwork_assembled.glb")
    out.append(folder / "formwork_assembled.glb")
    return out


def _colour_key(kind):
    return kind


# ── figures ──────────────────────────────────────────────────────────────────

TEX_RC = {"font.family": "serif", "font.size": 8, "mathtext.fontset": "cm", "axes.linewidth": 0.5}
ORDER = ("lower", "side", "slit", "upper")
LABEL = {"lower": "lower mould", "upper": "upper mould", "side": "side parts", "slit": "slit parts",
         "concrete": "cast module"}


def _section(solid, axis, c):
    """Shapely geometry of the section of a manifold with the plane axis = c ('x', 'y' or 'z'), in (y, z), (x, z)
    or (x, y): the solid turned so that the plane is horizontal and sliced there."""
    from shapely.geometry import Polygon
    if solid is None or solid.is_empty():
        return None
    if axis == "x":
        T = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    elif axis == "y":
        T = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    else:
        T = np.c_[np.eye(3), np.zeros(3)]
    return _plane_section(solid, T[:, :3], c)


def _plane_section(solid, R, c):
    """Shapely geometry of the section of a manifold with the plane r3 . p = c, in (r1 . p, r2 . p), R = rows
    r1, r2, r3."""
    from shapely.geometry import Polygon
    cs = solid.transform(np.c_[np.asarray(R, float), np.zeros(3)]).slice(float(c))
    rings = [np.asarray(r) for r in cs.to_polygons() if len(r) >= 3]
    if not rings:
        return None
    geom = None
    for r in rings:                                       # even-odd: every ring toggles
        P = Polygon(r).buffer(0)
        if P.area < 0.5:                                  # the zero-area contours a slice leaves on sheets
            continue
        geom = P if geom is None else geom.symmetric_difference(P)
    return geom


def _fill(ax, geom, colour, edge="k", lw=0.35, z=2, hatch=None, alpha=1.0):
    if geom is None or geom.is_empty:
        return
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    for g in (getattr(geom, "geoms", None) or [geom]):
        if g.geom_type != "Polygon":
            continue
        verts, codes = [], []
        for ring in [g.exterior] + list(g.interiors):
            c = np.asarray(ring.coords)
            verts += list(c)
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(c) - 2) + [MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=colour, edgecolor=edge, lw=lw, zorder=z,
                               hatch=hatch, alpha=alpha))


def fig_sections(F, cuts, path=None, windows=None, figsize=(6.3, 7.0), titles=None):
    """Sections of the closed formwork, one panel per (axis, c), each part in its colour and the cast module
    hatched.  windows = [(s0, s1, z0, z1)] zooms a panel."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    with plt.rc_context(TEX_RC):
        fig, axes = plt.subplots(len(cuts), 1, figsize=figsize, squeeze=False)
        for k, (ax, (axis, c)) in enumerate(zip(axes[:, 0], cuts)):
            for kind in ORDER:
                for d in F.parts.values():
                    if d["kind"] == kind:
                        _fill(ax, _section(d["solid"], axis, c), COLOUR[kind])
            _fill(ax, _section(F.cast_solid, axis, c), COLOUR["concrete"], hatch="////", z=3)
            ax.set_aspect("equal")
            ax.autoscale_view()
            if windows and windows[k]:
                s0, s1, z0, z1 = windows[k]
                ax.set_xlim(s0, s1)
                ax.set_ylim(z0, z1)
            other = "y" if axis == "x" else "x"
            ax.set_xlabel(f"${other}$ [mm]")
            ax.set_ylabel("$z$ [mm]")
            ax.tick_params(labelsize=7, width=0.5)
            ax.set_title(titles[k] if titles else f"({chr(97 + k)}) section ${axis} = {c:g}$ mm", fontsize=8, loc="left")
        handles = [Patch(facecolor=COLOUR[k], edgecolor="k", lw=0.35, label=LABEL[k]) for k in ORDER]
        handles.append(Patch(facecolor=COLOUR["concrete"], edgecolor="k", lw=0.35, hatch="////", label=LABEL["concrete"]))
        fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7, frameon=False)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        if path:
            fig.savefig(path, dpi=200, bbox_inches="tight")
            fig.savefig(Path(path).with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
    return path


def fig_plan(F, path=None, figsize=(6.3, 4.9)):
    """(a) the lower mould from below; (b) the parts in plan: segments of the moulds, side parts with their bolts,
    slit parts and the holes of the placeholders."""
    import matplotlib.pyplot as plt
    from shapely.geometry import box as sbox, MultiPoint
    L = F.layout
    with plt.rc_context(TEX_RC):
        fig, (a, b) = plt.subplots(1, 2, figsize=figsize)
        for d in F.of("lower").values():
            _fill(a, _shadow(d["mesh"]), COLOUR["lower"], lw=0.2)
        for p0, p1 in L["axes"]:
            a.plot(p0[0], p0[1], marker="o", ms=4.5, mfc="w", mec="k", mew=0.5, zorder=5)
        for bb in F.bolts:
            if bb["kind"] == "side":
                a.plot(bb["x"], bb["y"], marker="o", ms=2.0, mfc="w", mec="k", mew=0.4, zorder=5)
            elif bb["kind"] == "clamp":
                a.plot(bb["p"][0], bb["p"][1], marker="s", ms=2.5, mfc="w", mec="#cc071e", mew=0.5, zorder=5)
        a.set_title("(a) lower mould in plan, with its holes", fontsize=8, loc="left")
        for d in F.of("lower").values():
            lo, hi = d["mesh"].bounds
            _fill(b, sbox(lo[0], lo[1], hi[0], hi[1]), (1, 1, 1, 0), lw=0.6, z=2)
        for d in F.of("side").values():
            _fill(b, MultiPoint(d["mesh"].vertices[:, :2]).convex_hull, COLOUR["side"], lw=0.3, z=3)
        for d in F.of("slit").values():
            _fill(b, _shadow(d["mesh"]), COLOUR["slit"], lw=0.3, z=3)
        _fill(b, sbox(-L["X"], -L["Y"], L["X"], L["Y"]), (1, 1, 1, 0), edge=(0.3, 0.3, 0.3), lw=0.3, z=1)
        for bb in F.bolts:
            if bb["kind"] == "side":
                b.plot(bb["x"], bb["y"], marker="o", ms=2.0, mfc="w", mec="k", mew=0.4, zorder=5)
        for p0, p1 in L["axes"]:
            b.plot(p0[0], p0[1], marker="o", ms=4.5, mfc="none", mec="#00549f", mew=0.7, zorder=5)
        b.set_title("(b) parts in plan", fontsize=8, loc="left")
        for ax in (a, b):
            ax.set_aspect("equal")
            ax.autoscale_view()
            ax.set_xlabel("$x$ [mm]")
            ax.set_ylabel("$y$ [mm]")
            ax.tick_params(labelsize=7, width=0.5)
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=200, bbox_inches="tight")
            fig.savefig(Path(path).with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
    return path


def _shadow(m):
    """Plan shadow of a mesh (the union of its triangles seen from above)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    T = m.triangles[np.abs(m.face_normals[:, 2]) > 1e-6]
    return unary_union([Polygon(t[:, :2]).buffer(1e-4) for t in T])


def _render_items(F, lift=None, kinds=ORDER, cast=True, quarters=None):
    lift = lift or {}
    items = []
    for kind in kinds:
        for d in F.parts.values():
            if d["kind"] == kind and (quarters is None or d["quarter"] in quarters):
                m = d["mesh"].copy()
                m.apply_translation([0.0, 0.0, lift.get(kind, 0.0)])
                items.append((m, COLOUR[kind], 0.25))
    if cast:
        c = F.cast.copy()
        c.apply_translation([0.0, 0.0, lift.get("concrete", 0.0)])
        items.append((c, COLOUR["concrete"], 0.15))
    return items


def render(items, eye, target, size=(1400, 950), fov=30.0, light=(-0.4, -0.6, 1.0), bg=(1.0, 1.0, 1.0)):
    """PIL image of [(mesh, colour, gloss)]: perspective camera at `eye` looking at `target`, z-buffer (the
    nearest face wins), flat shading with a key light from `light` and a head light."""
    from PIL import Image
    W, H = int(size[0]), int(size[1])
    V = np.vstack([np.asarray(m.vertices, float) for m, _, _ in items])
    offs = np.cumsum([0] + [len(m.vertices) for m, _, _ in items])
    Fc = np.vstack([np.asarray(m.faces, int) + o for (m, _, _), o in zip(items, offs[:-1])])
    C = np.vstack([np.tile(np.asarray(c, float), (len(m.faces), 1)) for m, c, _ in items])
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = (target - eye) / np.linalg.norm(target - eye)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    D = V - eye
    xv, yv, zv = D @ r, D @ u, D @ f
    foc = (H / 2) / math.tan(math.radians(fov) / 2)
    px, py = W / 2 + foc * xv / zv, H / 2 - foc * yv / zv
    P0, P1, P2 = V[Fc[:, 0]], V[Fc[:, 1]], V[Fc[:, 2]]
    N = np.cross(P1 - P0, P2 - P0)
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
    view = eye - (P0 + P1 + P2) / 3
    view /= np.linalg.norm(view, axis=1)[:, None]
    N = np.where((N * view).sum(1)[:, None] < 0, -N, N)
    l = np.asarray(light, float) / np.linalg.norm(light)
    shade = 0.28 + 0.55 * np.clip(N @ l, 0, 1) + 0.25 * np.clip((N * view).sum(1), 0, 1)
    depth = np.full((H, W), np.inf)
    fid = np.full((H, W), -1)
    for k, (a, b, c) in enumerate(Fc):
        x0, y0, x1, y1, x2, y2 = px[a], py[a], px[b], py[b], px[c], py[c]
        i0, i1 = max(0, int(math.floor(min(x0, x1, x2)))), min(W - 1, int(math.ceil(max(x0, x1, x2))))
        j0, j1 = max(0, int(math.floor(min(y0, y1, y2)))), min(H - 1, int(math.ceil(max(y0, y1, y2))))
        if i1 < i0 or j1 < j0:
            continue
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue
        X, Y = np.meshgrid(np.arange(i0, i1 + 1) + 0.5, np.arange(j0, j1 + 1) + 0.5)
        w0 = ((x1 - X) * (y2 - Y) - (x2 - X) * (y1 - Y)) / area
        w1 = ((x2 - X) * (y0 - Y) - (x0 - X) * (y2 - Y)) / area
        w2 = 1.0 - w0 - w1
        ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not ins.any():
            if (i1 - i0) <= 1 and (j1 - j0) <= 1:            # smaller than a pixel: its centre pixel
                ins = np.zeros_like(X, bool)
                ins.flat[0] = True
                w0 = w1 = w2 = np.full_like(X, 1 / 3)
            else:
                continue
        z = 1.0 / (w0 / zv[a] + w1 / zv[b] + w2 / zv[c])
        sub = depth[j0:j1 + 1, i0:i1 + 1]
        upd = ins & (z < sub)
        sub[upd] = z[upd]
        fid[j0:j1 + 1, i0:i1 + 1][upd] = k
    img = np.ones((H, W, 3)) * np.asarray(bg, float)
    hit = fid >= 0
    img[hit] = np.clip(C[fid[hit]] * shade[fid[hit]][:, None], 0, 1)
    return Image.fromarray((img * 255).round().astype(np.uint8))


EXPLODED = dict(concrete=140.0, side=230.0, slit=330.0, upper=440.0)


def fig_render(F, path=None, views=None, size=(1400, 950), figsize=(6.3, 4.4), dist=2400.0):
    """Rendered views of the formwork, views = [dict(title, lift, kinds, cast, quarters, elev, azim)]; lift =
    {kind: dz} moves the parts apart along z, the direction they come off in."""
    import matplotlib.pyplot as plt
    views = views or [dict(title="exploded along $z$", lift=EXPLODED)]
    ims = []
    for v in views:
        lift = v.get("lift", {})
        items = _render_items(F, lift, v.get("kinds", ORDER), v.get("cast", True), v.get("quarters"))
        zc = 0.5 * (F.z_b + F.z_t + max(lift.values(), default=0.0))
        target = np.array([0.0, 0.0, zc])
        el, az = math.radians(v.get("elev", 28.0)), math.radians(v.get("azim", -62.0))
        eye = target + v.get("dist", dist) * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
                                                        math.sin(el)])
        ims.append((v.get("title", ""), render(items, eye, target, size=size, fov=30.0)))
    with plt.rc_context(TEX_RC):
        n = len(ims)
        fig, axes = plt.subplots(1, n, figsize=(figsize[0], figsize[1] / (1 if n == 1 else 1.7)), squeeze=False)
        for ax, (title, im) in zip(axes.ravel(), ims):
            ax.imshow(im)
            ax.set_axis_off()
            ax.set_title(title, fontsize=8, loc="left")
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return path


# ── tables of the inputs ─────────────────────────────────────────────────────

INPUTS = dict(
    dz="tolerance of the upper formwork per facet, which lies dz lower there (III, VI, VII)",
    cast="stage of the module cast (TMSEB for WB 2.0, TMS for WB 1.0)",
    t_slit="thickness of the slit part, so the slot is t_slit - h n_z wider than the plate of the neighbour",
    c_e="the slit part starts c_e before the end of the slot",
    d_open="diameter of the bolt openings, formed by M18 bolts as placeholders",
    h_formwork="thickness of each mould along z, the extrusion of its contact face",
    w_f="width of the side parts and of the strips of the moulds over them",
    t_flange="thickness of the flanges at the segment cuts (within the outline) and of the legs along x = +-X",
    cuts_x="segment cuts x = +-c of the moulds (None: as few as make every segment fit the bed)",
    cuts_y="segment cuts y = +-c of the moulds (None: as few as make every segment fit the bed; 182.75 for WB 2.0)",
    c_cut="clearance of an automatic cut from the slit part and the placeholders",
    z_top="top plane of the upper flanges",
    d_bolt="diameter of the bolts (M5) of the side parts, the flanges and the clamp bars",
    s_b="largest spacing of the bolts along a strip or a flange",
    insert="Ruthex RX-M5Sx5.8: bore, length, outer diameter, least wall",
    e_slit="the slit part reaches e_slit (along z) below the lower plane of facet VI",
    t_bar="largest thickness of a clamp bar along the normal of the plate",
    h_bar="height of the clamp bars normal to facet VI, on the back of the upper mould",
    l_bar="length of the clamp bars along y",
    y_bar="start of the upper and of the lower bar along y, from the start of the slit part",
    y_clamp="the two clamp bolts along y, from the start of the slit part",
    bed="build volume of the printer, x, y, z (a segment may lie turned on the bed)",
)

RULES = dict(
    t_w="h_formwork, the wall along a cliff of the contact face",
    d_hole="d_bolt + 0.3, clearance hole (5.3 as the 3dm)",
    d_cb="2 d_bolt + 1, head and washer",
    d_open="the input d_open, bolt opening formed by a placeholder",
    d_guide="d_open + 0.4, hole of a placeholder through the shells (18.4 as the 3dm)",
    r_s="d_bolt + 1.5, room around a head (d_cb / 2 + 1)",
    d_ins="bore of a Ruthex insert",
    l_ins="insert length + 1, depth of its bore",
    r_ins="outer radius of an insert + its least wall",
    a_p="flattest face printed without support",
    step="raster of the height maps",
)


def inputs_table(design):
    import pandas as pd
    rows = [{"input": f.name, "value": getattr(design, f.name), "meaning": INPUTS[f.name]} for f in fields(design)]
    return pd.DataFrame(rows).set_index("input")


def derived_table(design, wb):
    import pandas as pd
    der = derived(design, wb)
    rows = [{"length": k, "value": round(v, 2) if isinstance(v, float) else v, "rule": RULES.get(k, "")}
            for k, v in der.items()]
    return pd.DataFrame(rows).set_index("length")


def summary(F):
    """Key numbers of the formwork."""
    import pandas as pd
    P = part_table(F)
    count = lambda k: sum(1 for b in F.bolts if b["kind"].startswith(k))
    rows = {
        "outline of the module [mm]": f"{2 * F.layout['X']:.1f} x {2 * F.layout['Y']:.1f}",
        "lowest / highest point of the moulds [mm]": f"{F.z_b:.1f} / {F.z_t:.1f}",
        "segments of each mould": int((P["kind"] == "lower").sum()),
        "side parts / slit parts": f"{int((P['kind'] == 'side').sum())} / {int(P['kind'].str.startswith('slit').sum())}",
        "every part fits the bed": bool(P["fits"].all()),
        "concrete [L] (2.3 kg/L)": f"{F.cast.volume / 1e6:.2f} ({2.3 * F.cast.volume / 1e6:.1f} kg)",
        "PLA of the solids [kg]": round(P["PLA [g]"].sum() / 1000, 1),
        "M5 bolts of the side parts / flanges / clamp bars (into Ruthex inserts, but the flange bolts with a nut)":
            f"{count('side')} / {count('flange')} ({sum(1 for b in F.bolts if b.get('nut'))} with a nut across "
            f"x = 0, y = 0) / {count('clamp')}",
        "STL files (the half y > 0, UR and UL)": sum(1 for d in F.parts.values() if d.get("quarter") in ("UR", "UL")) + 1,
        f"placeholders M{F.der['d_open']:g} of the bolt openings": len(F.layout["axes"]),
    }
    return pd.DataFrame({"value": rows})
