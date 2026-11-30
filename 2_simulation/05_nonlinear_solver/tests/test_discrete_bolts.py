"""The discrete bolts of a nonlinear run (fesolver.nlrun.bolt_config, discrete_shanks, shank_weights; fesolver.mesh.head_annuli):
the shank is a beam from the head to the nut whose bending line the hole-wall rows follow, and the circle under the head and
the nut is imprinted in the mesh (user, 19 Nov 2026: "add the bolts discretely with the interface model ... the head of the
bolt has an interface with the modules and you need to consider it for the conforming mesh")."""
import numpy as np

from boxes import box, facet_with_normal
from fesolver.constraints import _bolt_frame, beam_stiffness
from fesolver.material import head_diameter
from fesolver.mesh import mesh_assembly, radial
from fesolver.nlrun import shank_weights


def test_head_diameter_m10_is_30():
    assert head_diameter(10) == 30.0 and head_diameter(12) == 37.0 and head_diameter(11) == 33.0


def _shank(u=(0.3, -0.2, 1.0), L=30.0):
    u = np.asarray(u, float); u /= np.linalg.norm(u)
    xh = np.array([5.0, -3.0, 2.0])
    Kb, props = beam_stiffness(210000.0, 0.3, 5.0, L)
    return dict(u=u, ref=0, new=1, sets={0: dict(x_P=xh), 1: dict(x_P=xh + L * u)}, Kb=Kb, props=props), xh


def test_shank_weights_follow_a_rigid_motion():
    """A rigid motion of the whole bolt (translation a, small rotation w): the end dofs in the frame are v = R^T (a + w x (x - o)),
    theta = R^T w; the bending line must give the same motion at every height, in any direction."""
    b, xh = _shank()
    e1, e2, n = _bolt_frame(b["u"]); R = np.column_stack([e1, e2, n])
    rng = np.random.default_rng(1)
    a, w, o = rng.normal(size=3), 0.01 * rng.normal(size=3), np.array([1.0, 2.0, 3.0])
    ends = [xh, xh + b["props"]["L"] * b["u"]]
    q = np.concatenate([np.concatenate([R.T @ (a + np.cross(w, x - o)), R.T @ w]) for x in ends])
    for s in (0.0, 0.2, 0.5, 0.9, 1.0):
        x = xh + s * b["props"]["L"] * b["u"]
        d = rng.normal(size=3); d -= (d @ n) * n; d /= np.linalg.norm(d)        # a radial direction (the wall rows)
        W = shank_weights(b, x, d).ravel()
        assert np.isclose(W @ q, (a + np.cross(w, x - o)) @ d, atol=1e-12)


def test_shank_weights_give_the_bending_line_of_the_beam():
    """A lateral force P at the nut, the head clamped: the deflection along the shank is the beam's (Euler-Bernoulli part of
    the Timoshenko beam, phi small for a long shank): v(s) = P s^2 (3 L - s) / (6 E I) scaled to the end value."""
    b, xh = _shank(L=200.0)
    e1, e2, n = _bolt_frame(b["u"])
    K = b["Kb"]; free = np.arange(6, 12)
    f = np.zeros(12); f[6] = 1.0                                              # along e_1 at the nut
    q = np.zeros(12); q[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    L = b["props"]["L"]
    for s in (0.25, 0.5, 0.75):
        v = shank_weights(b, xh + s * L * b["u"], e1).ravel() @ q
        ref = q[6] * (s ** 2 * (3 - s)) / 2.0                                  # the cantilever's shape, normalised to the tip
        assert np.isclose(v, ref, rtol=2e-2)


def _bolted_block(conforming):
    A = box(0, 0, 60, 0, 60, 0, 15)
    if conforming:
        A["conforming"] = True
    top = facet_with_normal(A, [0, 0, 1])
    A["holes"] = [dict(p0=np.array([30.0, 30.0, 0.0]), p1=np.array([30.0, 30.0, 15.0]), r=5.0, bolt=0, r_head=15.0, exit_facet=top)]
    return A, top


def test_head_circle_is_imprinted_on_the_exit_facet():
    """Both meshers: nodes on the circle r_head on the exit facet, and the facet's triangles split along it (none crosses it)."""
    for conforming in (False, True):
        A, top = _bolted_block(conforming)
        others = [box(1, 0, 60, 0, 60, -15, 0)] if conforming else []
        for o in others:
            o["conforming"] = True
        mesh = mesh_assembly([A] + others, 10.0)
        T = np.asarray(mesh.facet_tris[(0, top)])
        h = mesh.holes[(0, 0)]
        _, rho = radial(mesh.nodes[np.unique(T)], h)
        assert (np.abs(rho - 15.0) < 1e-6).sum() >= 8, conforming             # the circle is an edge of the mesh
        _, r3 = radial(mesh.nodes[T[:, :3]].reshape(-1, 3), h)
        r3 = r3.reshape(-1, 3)
        crossing = (r3.min(1) < 15.0 - 1e-6) & (r3.max(1) > 15.0 + 1e-6)
        assert not crossing.any(), conforming
        inside = T[r3.max(1) <= 15.0 + 1e-6]
        A_in = sum(0.5 * np.linalg.norm(np.cross(mesh.nodes[t[1]] - mesh.nodes[t[0]], mesh.nodes[t[2]] - mesh.nodes[t[0]])) for t in inside[:, :3])
        assert np.isclose(A_in, np.pi * (15.0 ** 2 - 5.0 ** 2), rtol=0.03), (conforming, A_in)
