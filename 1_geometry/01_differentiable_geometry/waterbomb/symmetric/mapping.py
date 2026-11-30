"""
WaterbombMapper — flat ↔ folded affine mapping via barycentric coordinates.

Each facet of the waterbomb module is a rigid panel, so its flat→folded map
is affine and fully determined by three non-collinear vertex correspondences.
Polygon membership uses fan-triangle decomposition; the map itself is evaluated
on the fixed reference triangle (first three vertices of each facet).
"""

import numpy as np

from .. import dual as D


# ── Newell normal and area: independent of which vertex comes first ───────────
def newell_normal(nodes):
    """Area-weighted normal of a planar polygon, summed over every edge.

    Unlike ``cross(P2 - P1, P3 - P1)`` this does not depend on which three
    vertices happen to be listed first, so it stays correct when the first
    three are collinear.  A polygon that has collapsed to a line or a point
    returns the zero vector, which is what callers test for.
    """
    P = D.asarr(nodes)
    n = np.zeros(3, dtype=P.dtype)
    for i in range(len(P)):
        n += np.cross(P[i], P[(i + 1) % len(P)])
    return 0.5 * n


def polygon_area(nodes):
    """Area of a planar polygon; exactly zero once the polygon has collapsed."""
    return float(np.linalg.norm(newell_normal(nodes)))


# ── consistent winding and the volume of a closed mesh ───────────────────────
def orient_faces(X, faces, tol=1e-9):
    """Return *faces* re-wound so that neighbours agree across every shared edge
    and the whole shell points outward.

    The package builds each face in whatever order its own construction gives,
    so the windings are not consistent between faces.  Any quantity that reads
    an orientation is wrong on the raw list: a signed volume, for instance,
    counts some cells with the wrong sign and comes out too large.  Faces whose
    area has collapsed are dropped first, because a face with no normal carries
    no orientation and would break the propagation across its edges.
    """
    X = np.asarray(X, dtype=float)
    faces = _weld(X, faces, tol)

    by_edge = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            by_edge.setdefault(frozenset((f[k], f[(k + 1) % len(f)])), []).append(fi)

    seen = [False] * len(faces)
    out = [None] * len(faces)
    for start in range(len(faces)):
        if seen[start]:
            continue
        seen[start], out[start] = True, faces[start]
        stack = [start]
        while stack:                                  # flood fill over shared edges
            f = out[stack.pop()]
            for k in range(len(f)):
                a, b = f[k], f[(k + 1) % len(f)]
                for fj in by_edge.get(frozenset((a, b)), ()):
                    if seen[fj]:
                        continue
                    g = faces[fj]
                    # neighbours agree when the shared edge runs the other way
                    fwd = any(g[m] == a and g[(m + 1) % len(g)] == b for m in range(len(g)))
                    seen[fj], out[fj] = True, (g[::-1] if fwd else g)
                    stack.append(fj)

    return [f[::-1] for f in out] if signed_volume(X, out) < 0 else out


def _weld(X, faces, tol=1e-9):
    """Merge coincident vertices, then drop the faces that no longer have three.

    Closing a slit makes two corners of a facet coincide, which turns the strip
    between them into a line and its side walls into slivers.  Simply deleting
    the zero-area faces would leave a hole in the shell, and a shell with a hole
    has no volume.  Welding first keeps it closed: the collapsed faces fall away
    because their vertices have become the same point, and the faces around them
    close up against each other.
    """
    X = np.asarray(X, dtype=float)
    scale = float(np.max(np.abs(X))) if X.size else 1.0
    snap = max(tol, tol * scale)
    key_of, rep = {}, {}
    for i, q in enumerate(X):
        k = tuple(np.round(q / snap).astype(np.int64))
        rep[i] = key_of.setdefault(k, i)

    out = []
    for f in faces:
        g = []
        for i in f:                                   # drop repeats, including wrap-around
            j = rep[i]
            if not g or g[-1] != j:
                g.append(j)
        if len(g) > 1 and g[0] == g[-1]:
            g.pop()
        if len(g) >= 3 and polygon_area(X[g]) > tol:
            out.append(g)
    return out


def signed_volume(X, faces):
    """Divergence-theorem volume of a closed mesh, positive for outward faces."""
    X = np.asarray(X, dtype=float)
    v = 0.0
    for f in faces:
        P = X[list(f)]
        for k in range(1, len(P) - 1):
            v += P[0] @ np.cross(P[k], P[k + 1])
    return v / 6.0


def solid_volume(X, faces):
    """Volume enclosed by a mesh whose faces may be wound inconsistently."""
    return abs(signed_volume(X, orient_faces(X, faces)))


# ── Gram system: barycentric coords of p in triangle (P1, P2, P3) ─────────────
def barycentric(p, P1, P2, P3):
    """Return barycentric coordinates (λ1, λ2, λ3) of *p* in triangle (P1,P2,P3).

    Works in any dimension ≥ 2 — dot products only, no 2-D projection needed.
    Raises ``numpy.linalg.LinAlgError`` if the triangle is degenerate.
    """
    e1, e2 = P2 - P1, P3 - P1
    r = p - P1
    G = np.array([[e1 @ e1, e1 @ e2],
                  [e1 @ e2, e2 @ e2]])
    l2, l3 = np.linalg.solve(G, [r @ e1, r @ e2])
    return 1.0 - l2 - l3, l2, l3


def _gram_det(P1, P2, P3):
    """Determinant of the Gram matrix of a triangle; zero when it is degenerate."""
    e1, e2 = P2 - P1, P3 - P1
    return (e1 @ e1) * (e2 @ e2) - (e1 @ e2) ** 2


# ── polygon membership: fan-triangulation sign test ───────────────────────────
def _in_polygon(p, nodes, eps=1e-10):
    """Return True if *p* lies inside (or on the boundary of) the convex polygon
    defined by *nodes* (array-like of shape (n, 3)).

    Uses a fan-triangle decomposition anchored at nodes[0]; each fan triangle is
    tested via barycentric coordinates — all non-negative ↔ point inside.
    """
    nodes = np.asarray(nodes, dtype=float)
    scale = float(np.max(np.abs(nodes))) or 1.0
    for j in range(1, len(nodes) - 1):
        # a fan triangle can be degenerate even when the polygon is not, and a
        # collapsed polygon contains nothing at all — skip rather than raise
        if _gram_det(nodes[0], nodes[j], nodes[j + 1]) <= (eps * scale ** 2) ** 2:
            continue
        l1, l2, l3 = barycentric(p, nodes[0], nodes[j], nodes[j + 1])
        if l1 >= -eps and l2 >= -eps and l3 >= -eps:
            return True
    return False


# ── affine map for ONE facet, fitted on ALL of its vertices ──────────────────
def facet_affine(src, dst, rcond=None):
    """Return the affine map carrying the *src* vertices of one rigid facet
    onto its *dst* vertices, fitted on every vertex at once.

    A rigid panel moves affinely, so three non-collinear correspondences are
    enough in principle.  Taking them from the first three rows, as a
    reference triangle does, makes the map fail whenever those three happen to
    be collinear, which is an accident of vertex labelling and not a property
    of the facet.  Fitting all vertices in homogeneous coordinates removes that
    dependence.  The system is consistent because the true affine map exists,
    so for a facet with area the fit reproduces it to rounding; for a facet
    that has collapsed to a line or a point the fit drops to the directions
    that survive, which is still exact along the collapsed facet, instead of
    raising.  Out-of-plane components of a query point are ignored, exactly
    as the barycentric form ignored them.
    """
    S = np.asarray(src, dtype=float)
    D = np.asarray(dst, dtype=float)
    c = S.mean(axis=0)
    Q = S - c

    # An orthonormal basis of the facet's own plane, taken from all of its
    # vertices at once.  Dropping the directions with no extent is what makes
    # the map well defined when the facet has collapsed, and it also performs
    # the projection onto the facet plane that the barycentric form did: a
    # query point is used through its in-plane coordinates only.
    sv, Vt = np.linalg.svd(Q, full_matrices=False)[1:]
    rank = int((sv > (sv[0] * 1e-12 if sv.size else 0.0)).sum())
    E = Vt[:rank]

    H = np.hstack([Q @ E.T, np.ones((len(S), 1))])
    W, *_ = np.linalg.lstsq(H, D, rcond=rcond)

    def _apply(p, c=c, E=E, W=W):
        u = (np.asarray(p, dtype=float) - c) @ E.T
        return np.append(u, 1.0) @ W

    return _apply


def _map_facet(p, src, dst):
    """Map *p* from the *src* configuration to the *dst* configuration for one
    facet.  Kept for callers that map a single point; ``facet_affine`` is the
    cheaper form when many points share a facet.
    """
    return facet_affine(src, dst)(p)


class WaterbombMapper:
    """Flat ↔ folded mapping for a waterbomb module.

    Parameters
    ----------
    wb_folded : WaterbombModule
        Module instance at the desired folding angle γ.  Must have
        ``zero_thickness_module()`` already called so that ``X_ur_ZTM`` and
        ``I_ur_SURFACES_ZTM`` are populated.
    wb_flat : WaterbombModule
        Module instance at γ → π/2 (flat limit).  Only ``X_ur_ZTM`` is read
        from this object; ``I_ur_SURFACES_ZTM`` is taken from *wb_folded*.

    Attributes
    ----------
    K : int
        Number of rigid facets.
    A : list of ndarray, shape (n_k, 3)
        Flat vertex positions for each facet.
    B : list of ndarray, shape (n_k, 3)
        Folded vertex positions for each facet.
    fold_k : list of callable
        ``fold_k[k](p)`` maps a flat point *p* to its folded position using
        facet *k*'s affine map.
    unfold_k : list of callable
        ``unfold_k[k](q)`` maps a folded point *q* back to flat space using
        facet *k*'s inverse affine map.

    Examples
    --------
    >>> mapper = WaterbombMapper(wb_folded=wb, wb_flat=wb_flat)
    >>> q, k_star = mapper.fold(p_flat)
    >>> p_recovered, _ = mapper.unfold(q)
    """

    def __init__(self, wb_folded, wb_flat):
        I_facets = wb_folded.I_ur_SURFACES_ZTM
        X_flat = wb_flat.X_ur_ZTM
        X_fold = wb_folded.X_ur_ZTM

        self.K = len(I_facets)
        self.A = [X_flat[face] for face in I_facets]
        self.B = [X_fold[face] for face in I_facets]

        # A facet whose area has gone to zero is no longer a facet.  This is
        # the normal state of the offset strips when e_x or e_y is set to
        # zero: the offsets are in-plane shifts, so closing one collapses the
        # strip it opens to a line while leaving the kinematics untouched.
        # Such a facet is kept in place so that facet indices stay stable for
        # callers, but it is flagged and skipped by the containment search.
        self.area = [polygon_area(A) for A in self.A]
        tol = max(1e-9, 1e-12 * max(self.area, default=0.0))
        self.degenerate = [ar <= tol for ar in self.area]

        # per-facet maps — capture Ak/Bk by value to avoid late-binding
        self.fold_k = [facet_affine(self.A[k], self.B[k]) for k in range(self.K)]
        self.unfold_k = [facet_affine(self.B[k], self.A[k]) for k in range(self.K)]

    # ── global fold ──────────────────────────────────────────────────────────
    def fold(self, p):
        """Map flat point *p* to the folded configuration.

        Searches all K facets to find the containing one (k*), then applies the
        per-facet affine map φ_k*^{π/2 → γ}.

        Parameters
        ----------
        p : array-like, shape (3,)
            Query point in the flat configuration (z ≈ 0).

        Returns
        -------
        q : ndarray, shape (3,), or None
            Folded position, or *None* if *p* lies outside all facets.
        k_star : int or None
            Index of the containing facet, or *None*.
        """
        p = np.asarray(p, dtype=float)
        for k in range(self.K):
            if self.degenerate[k]:
                continue
            if _in_polygon(p, self.A[k]):
                return self.fold_k[k](p), k
        return None, None

    # ── global unfold ────────────────────────────────────────────────────────
    def unfold(self, q):
        """Map folded point *q* back to the flat configuration.

        Searches all K facets to find the containing one (k*), then applies the
        per-facet inverse affine map φ_k*^{γ → π/2}.

        Parameters
        ----------
        q : array-like, shape (3,)
            Query point in the folded configuration.

        Returns
        -------
        p : ndarray, shape (3,), or None
            Flat position, or *None* if *q* lies outside all facets.
        k_star : int or None
            Index of the containing facet, or *None*.
        """
        q = np.asarray(q, dtype=float)
        for k in range(self.K):
            if self.degenerate[k]:
                continue
            if _in_polygon(q, self.B[k]):
                return self.unfold_k[k](q), k
        return None, None

    def __repr__(self):
        n_deg = sum(self.degenerate)
        tail = f", {n_deg} collapsed" if n_deg else ""
        return f"WaterbombMapper(K={self.K} facets{tail})"
