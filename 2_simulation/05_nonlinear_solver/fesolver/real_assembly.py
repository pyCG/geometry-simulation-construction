"""The WB1.0 assembly as it was tested (WB_1, WB_2): the real stacking of the pieces, not the package's (user, 16 Nov 2026:
"taking WB1.0 and its already calibrated module, can you simulate an assembly? like in the experiment", then, offered the
package's lattice or the real one: "Build the real stacking first").

The package stacks its z-extruded sheets directly, so its diagonal neighbour sits at (509.6, 423.1) mm; the real modules have
the 15 mm sheet normal to the facets and an 8 mm compensation pad between the stacked facets, and the bolt holes of
WB1.0.stp put the neighbour at (534.1, 450.0) mm (01_Symmetric_Waterbomb/WB1.0/wb10_parameters.json, "neighbour"). As the
drawing of the test (90_Papers/01_JP_Design/nc_review/make_test_setup.py), the pieces of the package's 2 x 2 assembly are
moved in x and y to that lattice, and the corner modules (the four full modules of the outer columns) rest on the pads of
the lower pieces (the centre module and the eight boundary pieces):

  lattice   every piece moved by b (k - 1), b its placement, k = s_real / s_package per axis;
  stacking  the stacked facets (a lateral quad of a lower piece, top side, and the underside of a corner module) are
            parallel; at the real lattice their planes are 8.97 mm apart along the normal, so the corner modules are moved
            down by (8.97 - t_pad) / n_z = 1.03 mm (the drawing: -1 mm read at one point);
  pads      a prism of t_pad along the normal over the overlap of the two facets: its bottom lies on the lower piece, its
            top on the corner module, so both interfaces are found exactly (geometry.touching_facets);
  webs      every piece its web as the module page builds it (waterbomb.symmetric.web): the full modules the xz web of
            15 mm, the half and quarter pieces also on their cut edges (built 30 mm, the piece keeps half; the H pieces
            have no web along y), the top flat at z_top (the deck's web, 144.6 mm) where the pocket would reach higher.

build(...) returns the solids (pieces, then pads, then webs, indices in that order) in the form of geometry.assembly_solids,
with ``role`` ("corner", "centre", "boundary", "pad", "web") and, for a pad, the pieces it joins (``joins``: lower, upper).
The interfaces: web to piece and pad to lower piece bonded, pad to corner module contact (``interfaces``)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .geometry import _clip_halfplane, _merge_points, _newell, _shoelace, assembly_solids, build_module, resolve_instructions

ROOT = Path(__file__).resolve().parent.parent
WB10_RECORD = ROOT.parents[1] / "1_geometry" / "01_differentiable_geometry" / "WB1.0" / "wb10_parameters.json"
WEB_BUILD = {"E": (15.0, 0.0), "V": (15.0, 30.0), "H": (30.0, 0.0), "Q": (30.0, 30.0)}   # (t_xz, t_yz) per piece type, as make_test_setup


def _solid(index, typ, X, faces, transform, role, X_LR=None, tol=1e-6):
    """A closed solid in the form of geometry.assembly_solids from points and loops (outward winding checked by the volume)."""
    from waterbomb.symmetric.atena import Atena
    X, faces = _merge_points(np.asarray(X, float), [list(map(int, f)) for f in faces if len(f) >= 3], tol)
    faces = Atena._orient_faces_outward(X, faces)
    nr = np.array([_newell(X[f]) for f in faces]); ar = np.linalg.norm(nr, axis=1); nr = nr / ar[:, None]
    vol = sum(X[f[0]] @ np.cross(X[f[k]], X[f[k + 1]]) for f in faces for k in range(1, len(f) - 1)) / 6.0
    if vol <= 0:
        raise ValueError(f"{role} {index}: facets not oriented outward (volume {vol:.3g})")
    return dict(index=int(index), type=typ, transform=transform, X=X, faces=faces, normals=nr, areas=ar,
                centroids=np.array([X[f].mean(axis=0) for f in faces]), volume=float(vol), X_LR=X_LR, role=role)


def _move(s, v):
    """The solid (and its rovings and placement) translated by v."""
    v = np.asarray(v, float)
    s["X"] = s["X"] + v; s["centroids"] = s["centroids"] + v
    A, b = s["transform"]; s["transform"] = (A, np.asarray(b, float) + v)
    if s.get("X_LR"):
        s["X_LR"] = {lay: {d: (np.asarray(Xr, float) + v, I) for d, (Xr, I) in per.items()} for lay, per in s["X_LR"].items()}
    return s


HALF_TURN = np.diag([-1.0, -1.0, 1.0])     # the half turn about z that brings the quarter piece Q_ll onto x, y >= 0


def _unplace(q):
    """The quarter piece Q_ll placed by the package (x' = A x + b) brought back onto the quarter x, y >= 0 of the module: X = (x' - b) A
    H with H the half turn about z (27 Nov 2026). WB1.0 is curved a little (c 0.015 mm above the flat c, the fold angle theta =
    -6.5e-5 rad), so A = R_x S_z is not a pure mirror and moving the piece back by -b alone left it turned by theta about x, up to
    0.027 mm off the module at y = 380.7 (the error of module_quarter_solids before this date). With the full inverse the piece lies
    on the module's own vertices to 1e-13 mm, 4 x its volume = the module (the waterbomb pieces are exact mirror cuts of E)."""
    A, b = (np.asarray(v, float) for v in q["transform"])
    M = A @ HALF_TURN
    f = lambda Y: (np.asarray(Y, float) - b) @ M                     # noqa: E731
    q["X"] = f(q["X"]); q["centroids"] = f(q["centroids"])
    if q.get("X_LR"):
        q["X_LR"] = {lay: {d: (f(Xr), I) for d, (Xr, I) in per.items()} for lay, per in q["X_LR"].items()}
    nrm = np.array([_newell(q["X"][fc]) for fc in q["faces"]]); ar = np.linalg.norm(nrm, axis=1)
    q.update(normals=nrm / ar[:, None], areas=ar, transform=(HALF_TURN.copy(), np.zeros(3)))   # its web: the Q_ll web turned by H
    return q


def _frame(n):
    t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, t); e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _web(mod, typ, t_xz, t_yz, z_top):
    """The web of one piece type in the module's own frame, the top flat at z_top (geometry.web_solid for any type)."""
    pieces = mod.web_pieces(mod.web_rects(t_xz, t_yz))
    clipped = []
    for name, P, floor, _ in pieces:
        Q = _clip_halfplane(np.asarray(P, float), floor, z_top)
        if len(Q) >= 3 and abs(_shoelace(Q)) > 1e-9:
            clipped.append((name, Q, floor, (z_top, 0.0, 0.0)))
    mod.X_ur_WEB, mod.I_ur_SURFACES_WEB = mod._column_solid(clipped)
    mod.t_xz, mod.t_yz = t_xz, t_yz
    return mod.catalogue_web(typ)


QUARTER_TYPES = {1: "Q_ll", 9: "Q_ul", 10: "Q_lr"}       # the 2 x 2 pieces the mid-planes cut: the centre module, H_u, V_r
QUARTER_WEB = {1: (15.0, 0.0), 9: (30.0, 0.0), 10: (15.0, 30.0)}   # their webs as built (t_xz, t_yz), each piece keeps half on a cut edge


UNIT_WEB = (15.0, 0.0)          # a corner quarter of the unit keeps half of its module's 15 mm xz web, no yz web (the full module has none)


def build(params, grid=None, neighbour=None, t_pad=8.0, web_top=144.6, kind="TMS", quarter=False, stacking="real", unit=False):
    """The tested assembly: the solids, their roles, the interfaces and the facts of the stacking (see the module docstring).

    unit and quarter together: the quarter x >= 0, y >= 0 of the unit, symmetry planes x = 0 and y = 0 (26 Nov 2026).

    unit (user, 24 Nov 2026: "a periodic assembly unit of WB1.0, it means it is the module + 4 quarters assembled to it"): the
    package's unit assembly (geometry.UNIT, the ATENA unit of atena/export): the full module 0 ("centre", the lower piece) and
    the quarters of its four diagonal neighbours ("corner", resting on it in contact and bolted, as the corner modules of the
    2 x 2 on its centre module); one pitch of the lattice, the outline through the axes of the four neighbours. Each quarter
    keeps half of its module's xz web (UNIT_WEB). grid is not used.

    quarter: only the quarter x >= x_c, y >= y_c of the 2 x 2 assembly, the mid-planes through the centre module's axes
    (user, 17 Nov 2026: "simulate a quarter of it with symmetric boundary conditions"). The stacking is mirror-symmetric
    about both (to 0.11 mm, the corner drop), so the three pieces the planes cut become the package's quarter pieces at the
    same placement (QUARTER_TYPES), the rest of the quarter stays whole and every piece outside is left out; the cut pieces
    keep their share of the built webs (QUARTER_WEB: the centre module half of its 15 mm xz web). ``symmetry`` of the result
    gives the planes (x_c, y_c); the solids are numbered from 0 again, ``full_index`` the number in the full assembly.

    stacking "package" (user, 18 Nov 2026: "remove the pad, and use the extruded version with h, so the module is
    compatible, but without the pad"): the pieces stay at the package's lattice of the TMS sheets extruded by h along z,
    where the underside of a corner module lies in the plane of the top of each lower piece it rests on (the facets
    coincide, nothing overlaps), so there is no pad and no drop; the corner modules touch the lower pieces in frictionless
    contact (``interfaces``), the bolts go straight through both sheets (``bolts``)."""
    from shapely.geometry import Polygon
    grid = grid or {"n_x": 2, "n_y": 2}
    if neighbour is None:
        neighbour = json.loads(WB10_RECORD.read_text())["neighbour"]["s"][:2]
    mod = build_module(params)
    instr = resolve_instructions("unit" if unit else grid)
    if quarter and not unit:
        if dict(grid) != {"n_x": 2, "n_y": 2}:
            raise ValueError("the quarter model is set up for the tested 2 x 2 assembly")
        instr = [[a, b, q, QUARTER_TYPES.get(b, t)] for a, b, q, t in instr]
    S = assembly_solids(mod, kind, instr)
    s_pkg = np.asarray(S[1]["transform"][1][:2], float)                       # module 1 is the diagonal neighbour of module 0
    k = np.asarray(neighbour, float) / s_pkg if stacking == "real" else np.ones(2)
    if stacking not in ("real", "package"):
        raise ValueError(f"stacking {stacking!r}: 'real' (the tested lattice on pads) or 'package' (the TMS sheets stacked directly)")
    xs = sorted({round(float(s["transform"][1][0]), 1) for s in S if s["type"] == "E"})
    for s in S:
        s["role"] = "boundary" if s["type"] != "E" else ("corner" if round(float(s["transform"][1][0]), 1) in (xs[0], xs[-1]) else "centre")
        if unit:                                                                # the full module lower, the four quarters on it
            s["role"], s["web_build"] = ("centre", None) if s["index"] == 0 else ("corner", UNIT_WEB)
        b = np.asarray(s["transform"][1], float)
        _move(s, [b[0] * (k[0] - 1), b[1] * (k[1] - 1), 0.0])
    symmetry = None
    if quarter and unit:                       # the unit quarter (user, 26 Nov 2026: "all modules need to be simulated as quarters ...
        # periodic unit quarter"): the quarter x >= 0, y >= 0 of the full module (the piece Q_ll of module_quarter_solids, half its
        # 15 mm xz web) and the corner quarter Q_ur that lies wholly in that quadrant; the planes x = 0 and y = 0 are the symmetry planes
        q = _unplace(assembly_solids(mod, kind, [[0, 1, 1, "Q_ll"]])[1])
        q.update(index=0, role="centre", web_build=QUARTER_WEB[1])
        c = next(s for s in S if s["role"] == "corner" and s["X"][:, 0].min() > -1.0 and s["X"][:, 1].min() > -1.0)
        c["full_index"] = c["index"]
        S = [q, c]
        S[1]["index"] = 1
        symmetry = dict(x=0.0, y=0.0, factor=4)
    elif quarter:
        S[1]["role"] = "centre"
        x_c, y_c = (float(v) for v in S[1]["transform"][1][:2])
        for s in S:
            s["web_build"] = QUARTER_WEB.get(s["index"])
        S = [s for s in S if s["X"][:, 0].max() > x_c + 1.0 and s["X"][:, 1].max() > y_c + 1.0]
        for i, s in enumerate(S):
            s["full_index"], s["index"] = s["index"], i
        symmetry = dict(x=x_c, y=y_c, factor=4)
    lower = [s for s in S if s["role"] != "corner"]; upper = [s for s in S if s["role"] == "corner"]

    def stacked():
        """(lower piece, its facet, corner module, its facet, plane gap along the lower facet's normal, overlap polygon in 3-D)."""
        out = []
        for lo in lower:
            b = np.asarray(lo["transform"][1])
            for fi, (f, n, c) in enumerate(zip(lo["faces"], lo["normals"], lo["centroids"])):
                if n[2] < 0.3 or abs(n[0]) > 0.05 or abs(n[1]) < 0.2 or n[1] * (c[1] - b[1]) <= 0:
                    continue                                                     # a lateral quad, top side, sloping outward
                e1, e2 = _frame(n); o = c
                PA = Polygon([((p - o) @ e1, (p - o) @ e2) for p in lo["X"][f]])
                for up in upper:
                    for fj, (g, m, d) in enumerate(zip(up["faces"], up["normals"], up["centroids"])):
                        if m @ n > -0.999:
                            continue
                        gap = float(n @ (d - c))
                        if not 0.0 < gap < 40.0:
                            continue
                        PB = Polygon([((p - o) @ e1, (p - o) @ e2) for p in up["X"][g]])
                        if not (PA.is_valid and PB.is_valid):
                            PA, PB = PA.buffer(0), PB.buffer(0)
                        ov = PA.intersection(PB)
                        if ov.area > 100.0:                                       # more than 1 cm2: a real overlap
                            out.append((lo, fi, up, fj, gap, n, o, e1, e2, ov))
        return out
    if stacking == "package":                                                   # the facets coincide: no pad, no drop
        solids = list(S); nxt = len(solids)
        from .geometry import touching_facets
        role = {s["index"]: s["role"] for s in S}
        interfaces = [dict(a=i, b=j, mode="contact") for i, j in sorted({(i, j) for i, _, j, _ in touching_facets(S)})
                      if "corner" in (role[i], role[j]) and role[i] != role[j]]
        if not interfaces:
            raise ValueError("no corner module touches a lower piece in the package stacking")
        gaps, dz = np.zeros(1), 0.0
    else:
        solids = None
    st = stacked() if stacking == "real" else [None]
    if not st:
        raise ValueError("no stacked facets found between the lower pieces and the corner modules")
    if stacking == "real":
        gaps = np.array([q[4] for q in st]); n_z = float(st[0][5][2])
        if np.ptp(gaps) > 0.05:
            raise ValueError(f"the stacked facets are not equally far apart: {gaps.min():.2f} to {gaps.max():.2f} mm")
        dz = -(float(gaps.mean()) - t_pad) / n_z                                # the corner modules down onto the pads
        for up in upper:
            _move(up, [0.0, 0.0, dz])
        st = stacked()
        solids = list(S); nxt = len(solids); interfaces = []
    for lo, fi, up, fj, gap, n, o, e1, e2, ov in (st if stacking == "real" else []):   # the pads: over the overlap, t_pad along the normal
        polys = [ov] if ov.geom_type == "Polygon" else list(ov.geoms)
        for poly in polys:
            P2 = np.asarray(poly.exterior.coords)[:-1]
            bot = np.array([o + x * e1 + y * e2 for x, y in P2]); top = bot + gap * n if abs(gap - t_pad) > 1e-6 else bot + t_pad * n
            m = len(bot); X = np.vstack([bot, top])
            faces = [list(range(m))[::-1], list(range(m, 2 * m))] + [[i, (i + 1) % m, m + (i + 1) % m, m + i] for i in range(m)]
            pad = _solid(nxt, "pad", X, faces, (np.eye(3), np.zeros(3)), "pad")
            pad["joins"] = (lo["index"], up["index"]); solids.append(pad)
            interfaces.append(dict(a=pad["index"], b=lo["index"], mode="bonded")); interfaces.append(dict(a=pad["index"], b=up["index"], mode="contact"))
            nxt += 1
    if web_top is not None:                                                     # the webs of every piece
        for s in S:
            t_xz, t_yz = s.get("web_build") or WEB_BUILD[s["type"][0]]
            Xw, Iw = _web(mod, s["type"], t_xz, t_yz, web_top)
            A, b = s["transform"]
            web = _solid(nxt, "W", np.asarray(Xw, float) @ np.asarray(A).T + np.asarray(b), Iw, s["transform"], "web")
            web["of"] = s["index"]; web.pop("web_build", None)
            solids.append(web); interfaces.append(dict(a=web["index"], b=s["index"], mode="bonded")); nxt += 1
    if stacking == "package":                                                   # one fragmented mesh: the shared surfaces conform
        for s in solids:
            s["conforming"] = True
    return dict(solids=solids, interfaces=interfaces, mod=mod, lattice_scale=k.tolist(), neighbour=list(map(float, neighbour)),
                gap=float(gaps.mean()), dz_corner=dz, t_pad=t_pad if stacking == "real" else 0.0, web_top=web_top, kind=kind, grid=grid,
                symmetry=symmetry, stacking=stacking)


CATALOGUE = ("E", "V_l", "V_r", "H_u", "H_l", "Q_ur", "Q_ul", "Q_ll", "Q_lr")


def package_quarter(mod, kind, instructions, quarter=True, centre=None, tol=1.0):
    """The package's own assembly (TMSEB or TMSB with the module's bolt_config, no pads, no webs) cut to its quarter x >= x_c,
    y >= y_c with the bolts of the package, for the WB2.0 runs of the paper (user, 27 Nov 2026: "WB2.0 single module, WB2.0
    periodic unit (module + 4 quarters), WB2.0 assembly as 2x2, and 2x3 TMSEB"; every model a quarter, user 26 Nov 2026). The
    WB1.0 path (build: the measured holes of WB1.0.stp, pads, webs) stays as it was.

    The mid-planes go through the centre of the plan box (or ``centre``). A piece that lies wholly in the quarter stays, one that
    lies wholly outside is left out, a piece the planes cut is replaced at the same placement by the largest catalogue piece that
    lies in the quarter and in the box of the cut piece (the half or the quarter of the cut piece: the waterbomb pieces are exact
    mirror cuts of E; checked by volume in the case facts), its placement checked to be unchanged; module 0, which the instruction list does not name, by its quarter x, y >= 0
    (module_quarter_solids' piece, when the planes are its own axes). The bolts: every bolt of the package's full assembly
    (assembly_bolts, the connections found geometrically) whose two plates are kept and whose axis pierces both kept solids; a bolt
    that pierces a kept piece but joins it to a dropped one, or pierces only one of its two kept plates, raises (it would cross
    the cut). Returns (solids from 0 with ``full_index`` and ``role`` "piece", bolt records as geometry.bolt_records, the
    instruction list with the cut types, symmetry {x, y, factor 4} or None, facts)."""
    from .geometry import _facet_containing, assembly_solids, touching_facets
    instr = [list(e) for e in instructions]
    S_full = assembly_solids(mod, kind, instr)
    X = np.vstack([s["X"] for s in S_full])
    c = np.asarray(centre, float) if centre is not None else 0.5 * (X.min(0) + X.max(0))[:2]
    keep, cut = [], {}
    for s in S_full:
        lo, hi = s["X"][:, :2].min(0), s["X"][:, :2].max(0)
        if not quarter or (lo >= c - tol).all():
            keep.append(s["index"])
        elif (hi > c + tol).all():
            keep.append(s["index"]); cut[s["index"]] = s
    changed = {}
    for i, s in cut.items():                                       # the catalogue piece in the quarter at the same placement
        if i == 0:
            if not np.allclose(c, 0.0, atol=1e-6):
                raise ValueError("module 0 is cut by mid-planes that are not its own axes: not set up")
            changed[0] = "Q (module 0, x, y >= 0)"
            continue
        best = None
        for t in CATALOGUE:
            trial = [list(e) if e[1] != i else [e[0], e[1], e[2], t] for e in instr]
            q = next(x for x in assembly_solids(mod, kind, trial) if x["index"] == i)
            inside = (q["X"][:, :2] >= c - tol).all() and (q["X"] >= s["X"].min(0) - tol).all() and (q["X"] <= s["X"].max(0) + tol).all()
            if inside and q["volume"] < s["volume"] - 1.0 and (best is None or q["volume"] > best[1]["volume"]):   # a part of the cut piece
                best = (t, q)
        if best is None:
            raise ValueError(f"piece {i} ({s['type']}): no catalogue piece lies in the quarter x >= {c[0]:.2f}, y >= {c[1]:.2f}")
        if not all(np.allclose(np.asarray(a, float), np.asarray(b, float), atol=1e-6) for a, b in zip(best[1]["transform"], s["transform"])):
            raise ValueError(f"piece {i}: the cut type {best[0]} moves the placement")
        changed[i] = best[0]
    instr_cut = [[e[0], e[1], e[2], changed.get(e[1], e[3])] for e in instr]
    S = assembly_solids(mod, kind, instr_cut)
    if 0 in changed:
        q0 = _unplace(assembly_solids(mod, kind, [[0, 1, 1, "Q_ll"]])[1])
        q0.update(index=0, type="Q", X_LR=q0.get("X_LR"))
        S[0] = q0
    new = {old: k for k, old in enumerate(keep)}
    out = []
    for old in keep:
        s = S[old]; s["full_index"], s["index"], s["role"], s["holes"] = old, new[old], "piece", []
        out.append(s)
    pairs = touching_facets(out)
    bolts = []
    for b in mod.assembly_bolts(instructions=instr, kind=kind):
        ax = {k: np.asarray(v, dtype=float) for k, v in b["axis"].items()}
        i, j = int(b["ref"]), int(b["new"])
        on = {}
        for m, p in ((i, ax["exit_ref"]), (j, ax["exit_new"])):
            if m in new:
                q = out[new[m]]
                ef, cf = _facet_containing(q, p, 1e-4), _facet_containing(q, ax["interface"], 1e-4)
                if (ef is None) != (cf is None):
                    raise ValueError(f"bolt m{i}-m{j}: its axis pierces piece {m} on one face only")
                if ef is not None:
                    on[m] = (ef, cf)
        if not on:
            continue
        if len(on) == 1:
            raise ValueError(f"bolt m{i}-m{j} at {np.round(ax['interface'], 1)}: it pierces only piece {next(iter(on))} of the quarter, it crosses the cut")
        u = ax["exit_new"] - ax["exit_ref"]; u /= np.linalg.norm(u)
        I, J = new[i], new[j]
        pair = next((p for p in pairs if {p[0], p[2]} == {I, J} and abs((ax["interface"] - out[p[0]]["centroids"][p[1]]) @ out[p[0]]["normals"][p[1]]) < 1e-4
                     and _facet_containing(out[p[0]], ax["interface"], 1e-4) == p[1]), None)
        rec = dict(index=len(bolts), ref=I, new=J, quadrant=int(b["quadrant"]), entry=int(b["entry"]), side=b["side"],
                   exit_ref=ax["exit_ref"], interface=ax["interface"], exit_new=ax["exit_new"], u=u,
                   r_b=float(b["r_shaft"]), r_head=float(b["r_head"]), h_head=float(b["h_head"]),
                   t_ref=float(np.linalg.norm(ax["interface"] - ax["exit_ref"])), t_new=float(np.linalg.norm(ax["exit_new"] - ax["interface"])),
                   pair=tuple(int(v) for v in pair) if pair is not None else None,
                   exit_facet={I: on[i][0], J: on[j][0]}, contact_facet={I: on[i][1], J: on[j][1]}, hole={})
        for m, p1 in ((I, ax["exit_ref"]), (J, ax["exit_new"])):
            rec["hole"][m] = len(out[m]["holes"])
            out[m]["holes"].append(dict(p0=ax["interface"].copy(), p1=np.asarray(p1, dtype=float).copy(), r=rec["r_b"], bolt=rec["index"]))
        bolts.append(rec)
    symmetry = dict(x=float(c[0]), y=float(c[1]), factor=4) if quarter else None
    facts = dict(pieces=len(out), cut={str(i): changed[i] for i in changed}, bolts=len(bolts), pairs=len(pairs), centre=[round(float(v), 3) for v in c])
    return out, bolts, instr_cut, symmetry, facts


def package_case_solids(case, mod, kind):
    """case["real"] = {"builder": "package", "instructions": [...] | "unit" | {"n_x", "n_y"}, "quarter": bool}: the solids of
    package_quarter, the bolt records stored on each solid as ``package_bolts`` (nlrun and run take them from there, after the
    lines are applied: apply_lines keeps the facets and the holes)."""
    from .geometry import resolve_instructions
    real = case["real"]
    S, B, _, _, _ = package_quarter(mod, kind, resolve_instructions(real.get("instructions", "unit")), quarter=bool(real.get("quarter", True)),
                                    centre=real.get("centre"))
    for s in S:
        s["package_bolts"] = B
    return S


def case_bolts(case, solids):
    """The bolts of a ``real`` case: the package's (builder "package", stored by package_case_solids) or the measured holes of WB1.0."""
    if (case.get("real") or {}).get("builder") == "package":
        return next((s["package_bolts"] for s in solids if "package_bolts" in s), [])
    return bolts(solids) if case.get("tie") == "contact" else []


def case_solids(case, mod, kind, instructions):
    """The solids of a case: the tested stacking when the case has ``real`` (then also the module it was built with), else the
    package's assembly; the same call for run_case, nlrun and the server, so a case runs as the page draws it."""
    from .geometry import assembly_solids
    from .geometry import extra_solids
    real = case.get("real")
    if real and real.get("builder") == "package":                 # the WB2.0 runs of the paper (27 Nov 2026): the package's assembly, its quarter
        return package_case_solids(case, mod, kind), mod
    if not real and case.get("module_quarter"):
        return module_quarter_solids(mod, kind, case.get("web")), mod
    if not real:
        S = assembly_solids(mod, kind, instructions, web=case.get("web"))
        return S + extra_solids(case.get("extra_solids"), len(S)), mod        # bonded additions of the case (the thickenings of an MDO design)
    material = case.get("material") or {}                 # the reinforcement grid of the material (l_x, l_y, n_layers), as the package
    params = {**(case.get("parameters") or {}), **{k: material[k] for k in ("l_x", "l_y", "n_layers") if k in material}}   # lays it
    R = build(params, grid=case.get("assembly"), neighbour=real.get("neighbour"), t_pad=real.get("t_pad", 8.0),
              web_top=real.get("web_top", 144.6), kind=kind, quarter=bool(real.get("quarter")), stacking=real.get("stacking", "real"),
              unit=bool(real.get("unit")))
    return R["solids"], R["mod"]


def ties(solids, pairs):
    """The interface of every touching pair of the tested stacking for pair_mode: contact where a corner module rests on a pad
    or (stacking "package") directly on a lower piece, bonded (node to surface) everywhere else: a pad on its lower piece, a
    web on its piece."""
    role = {s["index"]: s.get("role") for s in solids}
    out = {"default": "nts"}
    for i, _, j, _ in pairs:
        if {role[i], role[j]} == {"pad", "corner"} or ("corner" in (role[i], role[j]) and {role[i], role[j]} <= {"corner", "centre", "boundary"} and role[i] != role[j]):
            out["%d-%d" % tuple(sorted((int(i), int(j))))] = "contact"
    return out


def bolts(solids, record=None, d_b=10.0, d_head=17.0, h_head=6.5, tol=1e-3):
    """The bolts of the tested stacking as records of the solver (geometry.bolt_records' form) and the holes they cut.

    Every lower piece has the measured holes of WB1.0.stp (wb10_parameters.json "holes_ur", centres on the design surface,
    the underside), mirrored into the four quarters and placed with the piece. A hole under a pad carries a bolt: its axis is
    the pad's normal, from the underside of the lower piece (the head) through the lower piece, the pad and the corner module
    to the corner module's top (the nut). The fastening point of each plate couples to its own hole (bolt_point_sets: the hole
    wall and the annulus on the exit facet), the shank spans the pad between them; the pad has no hole. The corner module's own
    hole (A or B, measured) is checked to lie on that axis: ``miss`` is its distance in mm."""
    from shapely.geometry import Point, Polygon
    from .geometry import _facet_containing
    rec = json.loads((record or WB10_RECORD).read_text())
    H_ur = np.array([h["centre"] for h in rec["holes_ur"]], float)
    local = np.vstack([H_ur * [sx, sy, 1.0] for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])      # the 16 holes of a module
    by = {s["index"]: s for s in solids}
    for s in solids:
        s["holes"] = []
    out = []

    def hit(s, p, u, want):
        """The point where the line p + t u leaves (want = +1) or enters (want = -1) the solid s along u, and its facet."""
        best = None
        for fi, (f, n, c) in enumerate(zip(s["faces"], s["normals"], s["centroids"])):
            den = n @ u
            if want * den <= 1e-9:
                continue
            t = (n @ (c - p)) / den
            q = p + t * u
            if _facet_containing(s, q, 1e-3) == fi and (best is None or (t > best[0] if want > 0 else t < best[0])):
                best = (t, q, fi)
        return best
    joints = []                                                                  # (lower piece, corner module, normal up, frame, overlap, pad index)
    for pad in (s for s in solids if s.get("role") == "pad"):
        lo, up = by[pad["joins"][0]], by[pad["joins"][1]]
        n = -pad["normals"][int(np.argmin(pad["normals"][:, 2]))]               # the pad's normal, up: the bottom face's outward normal reversed
        bot = int(np.argmin(pad["normals"] @ n)); e1 = pad["X"][pad["faces"][bot][1]] - pad["X"][pad["faces"][bot][0]]; e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        o = pad["centroids"][bot]; joints.append((lo, up, n, o, e1, e2, Polygon([((q - o) @ e1, (q - o) @ e2) for q in pad["X"][pad["faces"][bot]]]), pad["index"]))
    if not joints:                                                               # stacking "package": the corner module on the lower piece, the facets coincide
        from .geometry import touching_facets
        for i, fi, j, fj in touching_facets(solids):
            ri, rj = by[i].get("role"), by[j].get("role")
            if "corner" not in (ri, rj) or ri == rj or not {ri, rj} <= {"corner", "centre", "boundary"}:
                continue
            (lo, fl), (up, fu) = ((by[i], fi), (by[j], fj)) if rj == "corner" else ((by[j], fj), (by[i], fi))
            n = lo["normals"][fl]; o = lo["centroids"][fl]; e1, e2 = _frame(n)
            PA = Polygon([((q - o) @ e1, (q - o) @ e2) for q in lo["X"][lo["faces"][fl]]]); PB = Polygon([((q - o) @ e1, (q - o) @ e2) for q in up["X"][up["faces"][fu]]])
            ov = PA.buffer(0).intersection(PB.buffer(0))
            for poly in ([ov] if ov.geom_type == "Polygon" else [g for g in ov.geoms if g.geom_type == "Polygon"]):
                if poly.area > 100.0:
                    joints.append((lo, up, n, o, e1, e2, poly, None))
    for lo, up, n, o, e1, e2, poly, pad_index in joints:
        A, b = lo["transform"]; P = local @ np.asarray(A).T + np.asarray(b)    # the lower piece's holes, on its underside
        for h in P:
            if _facet_containing(lo, h, 0.5) is None:
                continue                                                         # not a hole of this piece (cut away)
            if not poly.buffer(-d_head / 2).contains(Point((h - o) @ e1, (h - o) @ e2)):
                continue                                                         # not under this pad
            ent = hit(lo, h - 5 * n, n, -1); ext = hit(lo, h - 5 * n, n, +1)       # the underside (head) and the top of the lower piece
            cb = hit(up, ext[1], n, -1) if ext else None; ct = hit(up, ext[1], n, +1) if ext else None
            if not (ent and ext and cb and ct):
                raise ValueError(f"bolt at {np.round(h, 1)}: the axis does not cross piece {lo['index']} and corner {up['index']}")
            Au, bu = up["transform"]; Pu = local @ np.asarray(Au).T + np.asarray(bu)
            d = Pu - cb[1]; miss = float(np.min(np.linalg.norm(d - np.outer(d @ n, n), axis=1)))   # the corner module's nearest hole off the axis
            i, j = lo["index"], up["index"]; k = len(out)
            r = dict(index=k, ref=i, new=j, quadrant=0, entry=0, side="pad", exit_ref=ent[1], interface=0.5 * (ext[1] + cb[1]), exit_new=ct[1], u=n.copy(),
                     r_b=d_b / 2, r_head=d_head / 2, h_head=h_head, t_ref=float(np.linalg.norm(ext[1] - ent[1])), t_new=float(np.linalg.norm(ct[1] - cb[1])),
                     pair=None, exit_facet={i: ent[2], j: ct[2]}, contact_facet={i: ext[2], j: cb[2]}, hole={}, pad=pad_index, miss=miss)
            for m, p0, p1 in ((i, ext[1], ent[1]), (j, cb[1], ct[1])):
                r["hole"][m] = len(by[m]["holes"]); by[m]["holes"].append(dict(p0=np.asarray(p0, float).copy(), p1=np.asarray(p1, float).copy(), r=d_b / 2, bolt=k))
            out.append(r)
    return out


def module_quarter_solids(mod, kind="TMS", web=None):
    """The quarter x >= 0, y >= 0 of the single module, in the module's frame (user, 25 Nov 2026: "I want the perfect module, not
    an imperfect one, to break the symmetry, you can run a quarter symmetry on the single module"): the package's quarter piece
    Q_ll (the centre module of the 2 x 2 cut by both mid-planes) moved back by its placement, so its points are those of the
    module where x, y >= 0 (_unplace: on its vertices to 1e-13 mm since 27 Nov 2026, before 0.027 mm off), and its web the half of the 15 mm xz web
    on its side (QUARTER_WEB). The case puts u_x = 0 on x = 0, u_y = 0 on y = 0 and doubles nothing else: the reaction
    times 4 (``symmetry.factor``) is the module's."""
    from .geometry import assembly_solids
    S = assembly_solids(mod, kind, [[0, 1, 1, "Q_ll"]])
    q = _unplace(S[1]); q["index"] = 0; q["role"] = "module"
    out = [q]
    if web and (web.get("t_xz") or web.get("t_yz")):
        Xw, Iw = _web(mod, "Q_ll", float(web.get("t_xz") or 0.0), float(web.get("t_yz") or 0.0), float(web["z_top"]))
        w = _solid(1, "W", np.asarray(Xw, float) @ HALF_TURN.T, Iw, (HALF_TURN.copy(), np.zeros(3)), "web"); w["of"] = 0
        out.append(w)
    return out
