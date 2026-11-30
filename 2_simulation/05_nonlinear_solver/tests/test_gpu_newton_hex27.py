"""The device path of nonlinear.solve (FE_DEVICE=gpu, fesolver/gpu_newton.py + gpu_place.py: strains, internal force, tangent blocks,
the C2 law and the rovings on the Warp device) on a Hex27 mesh, as the tailored WB1.0 runs of the H100 jobs use it (user, 28 Nov
2026: "We can run on the GPU, the single and 2x2 modules of WB1.0 with 40mm mesh"): 27 points per element, 81 dofs, the eight
corners of the projected crack band, the rovings cut at the faces of the Hex27 hosts. Against the CPU path of the same structure
(the compiled blocks of fe_struct, FE_STRUCT_MIN_DOFS=0 as the job sets it). Warp on FE_WARP_DEVICE (the CPU on the Mac), the
factorisation on the CPU (FE_LINSOLVE=direct; cuDSS on the cluster)."""
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from fesolver import fe_struct as fs  # noqa: E402
from fesolver import hex27  # noqa: E402
from fesolver import nonlinear as nl  # noqa: E402
from fesolver.cementitious2 import Cementitious2  # noqa: E402
from fesolver.constraints import build_T  # noqa: E402

pytestmark = pytest.mark.skipif(not fs.FAST, reason="the reference path is set (FE_STRUCT or FE_KERNELS = reference)")
KEYS = ("FE_DEVICE", "FE_LINSOLVE", "FE_DEVICE_SOLVER", "FE_DEVICE_PREC", "FE_DEVICE_OP", "FE_DEVICE_PRECISION", "FE_DEVICE_PLACE",
        "FE_DEVICE_LAW", "FE_DEVICE_D1", "FE_PROFILE", "FE_PROFILE_EVERY")


def _beam27():
    """A 200 x 40 x 20 mm beam of 10 x 2 x 1 Hex27, the inner nodes moved a little (curved elements)."""
    X, H = hex27.box_mesh(200.0, 40.0, 20.0, 10, 2, 1)
    rng = np.random.default_rng(2)
    inner = (X[:, 0] > 1e-9) & (X[:, 0] < 200 - 1e-9) & (X[:, 1] > 1e-9) & (X[:, 1] < 40 - 1e-9) & (X[:, 2] > 1e-9) & (X[:, 2] < 20 - 1e-9)
    X = X.copy()
    X[inner] += 0.4 * rng.uniform(-1, 1, (int(inner.sum()), 3))
    return X, H


def _tied(X, n):
    """The left face clamped, the right face pushed down 0.4 mm, one top node tied to the mean of two others (a bonded interface)."""
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9)
    right = np.flatnonzero(np.abs(X[:, 0] - 200.0) < 1e-9)
    rows = {3 * int(p) + c: {} for p in left for c in range(3)}
    values = {}
    for p in right:
        rows[3 * int(p) + 2] = {}
        values[3 * int(p) + 2] = -0.4
    a, b, c = (int(p) for p in np.flatnonzero((X[:, 2] > 20.0 - 1e-9) & (X[:, 0] > 40.0) & (X[:, 0] < 160.0))[:3])
    rows[3 * a + 2] = {3 * b + 2: 0.5, 3 * c + 2: 0.5}
    return build_T(n, rows, values)


def _rovings(X, H):
    bars = [((5.0, y, 4.0), (195.0, y, 4.0), 1.8, "warp") for y in (8.0, 20.0, 32.0)] + [((5.0, 6.0, 3.0), (195.0, 34.0, 15.0), 0.7, "weft")]
    return nl.Reinforcement(X, H, bars, E_r=110000.0, f_y=1500.0, eps_y=1500.0 / 110000.0, step=10.0, element="HEX27", pieces="host")


def _run(monkeypatch, device, band):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(fs, "MIN_DOFS", 0)                       # FE_STRUCT_MIN_DOFS=0: the compiled structure on this small model
    monkeypatch.setenv("FE_DEVICE", device)
    monkeypatch.setenv("FE_LINSOLVE", "direct")
    X, H = _beam27()
    n = 3 * len(X)
    T, keep, slaves, Wf, g = _tied(X, n)
    rd = np.flatnonzero(np.abs(g) > 0)
    law = Cementitious2(E=30000.0, nu=0.2, ft=3.0, fc=-40.0, Gf=0.1, wd=-0.5, fc0=-30.0, eps_cp=-0.002, fc_red=None,
                        crush_kills_tension=False, band=band)
    return nl.solve(X, H, law, {}, constraint=dict(T=T, g=g), reaction_fn=lambda f, lam: float(f[rd].sum()), reinf=_rovings(X, H),
                    n_steps=4, max_iter=40, tol=1e-4, implicit=True, update_tangent=True, ngp=27, element="HEX27", log=lambda s: None)


@pytest.mark.parametrize("band", ["projected", "volume"])
def test_device_path_on_hex27_equals_the_cpu_path(monkeypatch, band):
    """The four steps of the cracking Hex27 beam: the same reactions on the device path as on the CPU path to 1e-9 of the peak (sums
    in another order only), cracks in it, and the run went through the device path (its timers are in hist)."""
    a = _run(monkeypatch, "cpu", band)
    b = _run(monkeypatch, "gpu", band)
    assert "device" not in a["hist"]
    assert "device" in b["hist"] and b["hist"]["device"]["calls_law_device"] > 0      # the C2 law ran on the Warp device
    Fa, Fb = np.array(a["hist"]["reaction"]), np.array(b["hist"]["reaction"])
    assert len(Fa) == len(Fb) == 4
    assert b["state"]["kt"].max() > 0                              # it cracked
    from fesolver import warp_kernels as wk
    if wk.device().is_cuda:
        # the atomic sums of the GPU kernels have no fixed order (CLAIX H100, 24 Nov 2026): the last bits differ from launch to
        # launch, and the Newton iteration of a cracking run can carry them further; the WB1.0 module run kept dF/F 5.7e-13
        assert np.all(np.abs(Fb - Fa) <= 1e-7 * np.abs(Fa).max()), (Fa, Fb)
    else:
        assert np.all(np.abs(Fb - Fa) <= 1e-9 * np.abs(Fa).max()), (Fa, Fb)
        assert a["hist"]["iters"] == b["hist"]["iters"]


def test_below_min_dofs_the_device_switch_is_refused(monkeypatch):
    """Without FE_STRUCT_MIN_DOFS=0 a model under fe_struct.MIN_DOFS (20 000) has no compiled structure; FE_DEVICE=gpu used to fall
    back to the sparse matrices of the CPU without a word (the WB1.0 module quarter had 19 629 dofs with two element layers), since
    28 Nov 2026 it is an error that names the switch (coordinator: a "gpu" run is always fully GPU, no silent CPU fallback)."""
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(fs, "MIN_DOFS", 20000)
    monkeypatch.setenv("FE_DEVICE", "gpu")
    monkeypatch.setenv("FE_LINSOLVE", "direct")
    X, H = _beam27()
    n = 3 * len(X)
    assert n < 20000
    T, keep, slaves, Wf, g = _tied(X, n)
    law = Cementitious2(E=30000.0, nu=0.2, ft=3.0, fc=-40.0, Gf=0.1, wd=-0.5, fc0=-30.0, eps_cp=-0.002, fc_red=None,
                        crush_kills_tension=False, band="volume")
    with pytest.raises(ValueError, match="FE_STRUCT_MIN_DOFS=0"):
        nl.solve(X, H, law, {}, constraint=dict(T=T, g=g), n_steps=1, max_iter=20, tol=1e-3, implicit=True, update_tangent=True,
                 ngp=27, element="HEX27", log=lambda s: None)
