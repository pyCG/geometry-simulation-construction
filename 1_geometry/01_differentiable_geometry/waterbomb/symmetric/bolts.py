"""
Bolts — solid bolt geometry on an instruction assembly (TMSEB / TMSB).

TMSB uses its own entries, bolt_entries_TMSB: the TMSEB ones moved
into the TMS contact regions at edge distance e_b (see TMSB.py).  Each
bolt entry describes TWO bolt axes at the quadrant-1 (ur) connection of the
UR quarter:

    (c_outer, c_outer_proj)   bolt through the module's own extension flap
    (c_inner, c_inner_proj)   the neighbour's flap bolt piercing this module

In both pairs the FIRST point is the interface — it lies on the contact
plane where the neighbour's plate rests — and the second is the exit on
the module's own free surface, the PERPENDICULAR projection of the
interface point through the plate (facet normal = bolt axis).  The far
exits through the OTHER module of the connection (c_outer_far /
c_inner_far) come from the involution T (linear part A, A² = I,
T(c_inner) = c_outer): T maps the neighbour's plate onto the module's
own, so c_outer_far = T(c_inner_proj) and c_inner_far = T(c_outer_proj).
They are NOT the mirror points 2c − p — the two plates of a connection
generally differ in thickness along the axis (vertical extrusion of
differently tilted facets), so every exit is an exact projection onto its
own plate.  Every bolt of a connection is still known from the reference
module alone.  For quadrants 2/3/4 the bolt points are the images under
the module's own mirror symmetries (M_x / S_z / M_y), exactly like the
quadrant transforms.

The bolt solid is a closed shell of EXTERNAL surfaces only — no interior
faces.  Along the axis (a = reference-module side, b = placed-module side):

    cap a          n-gon on the head outer plane
    head a         lateral quads, radius d_head/2
    bearing a      annulus quads ON the module's free surface plane
    shaft a        lateral quads, radius d_b/2 — through the ref module
    shaft b        lateral quads               — through the new module
    bearing b      annulus quads on the neighbour's free surface plane
    head b         lateral quads
    cap b          n-gon

The shaft is SPLIT at the interface ring: the two cylinder bands share the
nodes on the contact plane, so each band matches the bolt hole of one
module and the FE mesh conforms across the connection.  All bolt
parameters (d_b, d_head, h_head, n_seg — and the positioning bolt_config,
e_b, d1, d2 consumed by TMSEB) default to the WaterbombModule constructor
values; compute_TMSEB_LR cuts its holes with the same d_b, so shaft and
holes always agree.  All faces wind outward (consistent with the catalogue
surface convention).
"""
import numpy as np
import k3d
import ipywidgets

from .catalogue import SURFACE_OPACITY

BOLT_COLOR = 0x777788

#: quadrant → (s_x, s_y) mirror signs of the corner (same map as the
#: quadrant transforms: 1 = ur, 2 = ul, 3 = ll, 4 = lr)
QUADRANT_SIGNS = {1: (1, 1), 2: (-1, 1), 3: (-1, -1), 4: (1, -1)}


class Bolts:
    """Mixin that builds and visualises the bolt solids of an
    ``instructions`` assembly of TMSEB or TMSB modules."""

    # ── one bolt solid ────────────────────────────────────────────────────────

    @staticmethod
    def _bolt_frame(p_exit_ref, c_interface):
        """Orthonormal frame of a bolt axis: u from the ref-side exit to
        the interface, e1 / e2 spanning the ring plane with e1 × e2 = u —
        the shared convention of bolt_solid and the ATENA hole circles, so
        coincident rings are discretised / drawn identically."""
        u = np.asarray(c_interface, dtype=float) - np.asarray(p_exit_ref, dtype=float)
        u /= np.linalg.norm(u)
        seed = np.array([0.0, 0.0, 1.0])
        if abs(u @ seed) > 0.9:
            seed = np.array([1.0, 0.0, 0.0])
        e1 = np.cross(seed, u); e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        return u, e1, e2

    @staticmethod
    def bolt_solid(c_interface, p_exit_ref, r_shaft, r_head, h_head, n_seg=32,
                   p_exit_new=None):
        """Closed outer shell of one bolt from its axis points.

        Parameters
        ----------
        c_interface : (3,) interface point on the contact plane
        p_exit_ref  : (3,) exit point on the reference module's free surface
        r_shaft, r_head, h_head : shaft radius, head radius, head height
        n_seg       : circle segments (ring discretisation)
        p_exit_new  : (3,) exit point on the placed module's free surface —
              the exact perpendicular projection of the interface onto that
              plate.  Defaults to the mirror 2c − p, which is exact only
              when both plates have the same thickness along the axis.

        Returns
        -------
        X     (7·n_seg, 3) nodes — 7 rings of n_seg nodes along the axis
        I     face loops: 2 n-gon caps + 6·n_seg quads, wound outward
        rings {name: (n_seg,) node indices} — axis order a → b:
              head_a_top, head_a_base, shaft_a, interface, shaft_b,
              head_b_base, head_b_top;  'interface' is shared by both
              shaft bands (the conforming split)
        axis  {name: (3,)} — cap_a, exit_ref, interface, exit_new, cap_b
        """
        c = np.asarray(c_interface, dtype=float)
        p = np.asarray(p_exit_ref, dtype=float)
        q = (2 * c - p if p_exit_new is None
             else np.asarray(p_exit_new, dtype=float))
        # axis (ref side → new side) + ring basis parallel to the plate faces
        u, e1, e2 = Bolts._bolt_frame(p, c)

        theta = 2.0 * np.pi * np.arange(n_seg) / n_seg
        circle = np.outer(np.cos(theta), e1) + np.outer(np.sin(theta), e2)

        # ring stations along the axis (s = 0 at the ref-side free surface)
        stations = [
            (p - h_head * u, r_head),    # 0 head_a_top   (cap a plane)
            (p,              r_head),    # 1 head_a_base  (bearing a)
            (p,              r_shaft),   # 2 shaft_a
            (c,              r_shaft),   # 3 interface    (conforming split)
            (q,              r_shaft),   # 4 shaft_b
            (q,              r_head),    # 5 head_b_base  (bearing b)
            (q + h_head * u, r_head),    # 6 head_b_top   (cap b plane)
        ]
        X = np.vstack([centre + r * circle for centre, r in stations])
        R = [np.arange(n_seg) + i * n_seg for i in range(7)]

        def band(ra, rb):
            """Ring of quads between two consecutive rings (outward)."""
            return [[int(ra[k]), int(ra[(k + 1) % n_seg]),
                     int(rb[(k + 1) % n_seg]), int(rb[k])]
                    for k in range(n_seg)]

        I = [list(map(int, R[0][::-1]))]         # cap a  (normal −u)
        I += band(R[0], R[1])                    # head a lateral
        I += band(R[1], R[2])                    # bearing a annulus (+u)
        I += band(R[2], R[3])                    # shaft, ref-module band
        I += band(R[3], R[4])                    # shaft, new-module band
        I += band(R[4], R[5])                    # bearing b annulus (−u)
        I += band(R[5], R[6])                    # head b lateral
        I += [list(map(int, R[6]))]              # cap b  (normal +u)

        rings = {name: R[i] for i, name in enumerate(
            ("head_a_top", "head_a_base", "shaft_a", "interface",
             "shaft_b", "head_b_base", "head_b_top"))}
        axis = {
            "cap_a": p - h_head * u,
            "exit_ref": p,
            "interface": c,
            "exit_new": q,
            "cap_b": q + h_head * u,
        }
        return X, I, rings, axis

    # ── bolts of an assembly ──────────────────────────────────────────────────

    def assembly_bolts(self, instructions=None, d_b=None, d_head=None,
                       h_head=None, n_seg=None, assembled=None, tol=1e-6,
                       kind="TMSEB"):
        """Bolt solids of every connection of a TMSEB (or TMSB, *kind*)
        instruction assembly.

        Connections are detected GEOMETRICALLY (assembly_connections), not
        read off the instruction list: a module placed with reference to
        one neighbour is bolted to every module whose corner it shares,
        including those its instruction never names.  Each connection
        yields one bolt per (bolt entry, side) — 4 with the default
        two-entry bolt_config.  Connections where either module's
        catalogue type lacks the shared corner quarter carry no flap and
        are skipped.

        Parameters
        ----------
        d_b, d_head, h_head, n_seg
            shaft diameter, head diameter, head height, circle segments —
            each defaults to the value given to the WaterbombModule
            constructor, so the shafts always match the compute_TMSEB_LR
            holes (both use the constructor's d_b)
        assembled  reuse an existing assemble_instructions(kind, ...) result

        Returns a list of dicts:
            ref, new, quadrant   the connection
            entry, side          bolt_entries index (bolt_entries_TMSB for
                                 TMSB) and 'outer' | 'inner'
            X, I, rings, axis    bolt_solid output, in global coordinates
            r_shaft, r_head, h_head
        """
        if assembled is None:
            assembled = self.assemble_instructions(kind, instructions, tol)
        modules = {m["index"]: m for m in assembled}

        r_shaft = 0.5 * (d_b if d_b is not None else self.d_b)
        r_head = 0.5 * (d_head if d_head is not None else self.d_head)
        h_head = h_head if h_head is not None else self.h_head
        n_seg = n_seg if n_seg is not None else self.n_seg
        if r_head <= r_shaft:
            raise ValueError(
                f"head diameter {2 * r_head} must exceed shaft diameter {2 * r_shaft}"
            )

        bolts = []
        for ref_idx, new_idx, q in self.assembly_connections(assembled, tol):
            ref_m, new_m = modules[ref_idx], modules[new_idx]
            # q is the shared corner in BOTH modules' local frames (the
            # quadrant transform is a mutual involution), so the bolt
            # corner and the quarter check use the same signs on each side
            signs = QUADRANT_SIGNS[q]
            _, quarters_ref = self._catalogue_signs(ref_m["type"])
            _, quarters_new = self._catalogue_signs(new_m["type"])
            if signs not in quarters_ref or signs not in quarters_new:
                if new_m.get("ref") == ref_idx or ref_m.get("ref") == new_idx:
                    # only instruction-explicit pairs warn — detected
                    # neighbours without a shared quarter are simply unbolted
                    print(f"connection m{ref_idx}-m{new_idx} (q{q}): "
                          f"no shared corner quarter — no bolts")
                continue

            A_ref, b_ref = ref_m["transform"]
            R = A_ref @ np.diag([signs[0], signs[1], 1.0])
            entries = self.bolt_entries_TMSB if kind == "TMSB" else self.bolt_entries
            for entry_idx, entry in enumerate(entries):
                for side, (c_key, p_key, q_key) in (
                    ("outer", ("c_outer", "c_outer_proj", "c_outer_far")),
                    ("inner", ("c_inner", "c_inner_proj", "c_inner_far")),
                ):
                    c = R @ entry[c_key] + b_ref
                    p = R @ entry[p_key] + b_ref
                    q_exit = R @ entry[q_key] + b_ref
                    X, I, rings, axis = self.bolt_solid(
                        c, p, r_shaft, r_head, h_head, n_seg,
                        p_exit_new=q_exit)
                    bolts.append({
                        "ref": ref_idx, "new": new_idx,
                        "quadrant": q,
                        "entry": entry_idx, "side": side,
                        "X": X, "I": I, "rings": rings, "axis": axis,
                        "r_shaft": r_shaft, "r_head": r_head, "h_head": h_head,
                    })
        return bolts

    # ── visualisation ─────────────────────────────────────────────────────────

    def plot_assembly_bolts(self, instructions=None, d_b=None, d_head=None,
                            h_head=None, n_seg=None, reinforcement=False,
                            bolt_color=BOLT_COLOR, point_size=5, tol=1e-6,
                            kind="TMSEB"):
        """plot_instructions of the TMSEB (or TMSB) assembly plus the bolt
        solids.

        The bolt parameters default to the WaterbombModule constructor
        values.  The opacity slider controls the module surfaces only — the
        bolts stay solid so they remain visible through the plates."""
        vbox = self.plot_instructions(
            kind, instructions, reinforcement=reinforcement,
            point_size=point_size, tol=tol,
        )
        plot = next(ch for ch in vbox.children if isinstance(ch, k3d.Plot))

        bolts = self.assembly_bolts(instructions, d_b=d_b, d_head=d_head,
                                    h_head=h_head, n_seg=n_seg, tol=tol,
                                    kind=kind)
        for bolt in bolts:
            tris = self._triangulate_faces(bolt["X"], bolt["I"])
            plot += k3d.mesh(
                bolt["X"].astype(np.float32), tris, color=bolt_color,
                opacity=1.0, side="double",
                name=(f"bolt m{bolt['ref']}-m{bolt['new']} q{bolt['quadrant']} "
                      f"e{bolt['entry']} {bolt['side']}"),
            )
        return vbox
