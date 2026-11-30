"""fesolver/gpu_place.py: with none of its switches set, make_path gives the plain gpu_newton.DevicePath (the runs of before, number
for number); SolverPath gives the same strains, internal force, blocks and tangent as DevicePath, with and without FE_PROFILE; the
placement switch; the matrix-free tangent and its product. Warp on FE_WARP_DEVICE (the CPU on the Mac)."""
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from fesolver import gpu_newton as gn  # noqa: E402
from fesolver import gpu_place as gpl  # noqa: E402
from fesolver import phase_profile as pp  # noqa: E402
from tests.test_gpu_newton import reference_Ke, small_problem  # noqa: E402

KEYS = ("FE_DEVICE_SOLVER", "FE_DEVICE_PREC", "FE_DEVICE_OP", "FE_DEVICE_PRECISION", "FE_DEVICE_PLACE", "FE_PROFILE", "FE_PROFILE_EVERY")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    pp.reset()


def _paths(p, Dfix):
    op = p["op"]
    a = gn.DevicePath(op, p["B"], p["V"], p["W"], p["tets"], Dfix, [], None, log=lambda s: None)
    b = gpl.SolverPath(op, p["B"], p["V"], p["W"], p["tets"], Dfix, [], None, log=lambda s: None)
    return a, b


def test_without_switches_the_plain_path():
    p = small_problem()
    op = p["op"]
    path = gpl.make_path(op, p["B"], p["V"], p["W"], p["tets"], np.zeros((op.nb, 3, 3)), [], None, lambda s: None)
    assert type(path) is gn.DevicePath


@pytest.mark.parametrize("profile", ["0", "1"])
def test_the_same_numbers_as_the_plain_path(monkeypatch, profile):
    monkeypatch.setenv("FE_PROFILE", profile)
    monkeypatch.setenv("FE_PROFILE_EVERY", "1")
    p = small_problem(4)
    Dfix = 1e-3 * p["op"].blocks(reference_Ke(p))
    a, b = _paths(p, Dfix)
    u = p["rng"].standard_normal(p["n"])
    assert np.array_equal(a.strains(u), b.strains(u))          # no atomics: the same bits on every device
    sigs = [p["rng"].standard_normal((len(p["tets"]), 6)) for _ in p["B"]]
    fa, Ka = a.assemble(sigs, p["D"])
    fb, Kb = b.assemble(sigs, p["D"])
    Ta = a.tangent(Ka, [])
    Tb = b.tangent(Kb, [])
    pairs = [(fa, fb), (Ka.arr.numpy(), Kb.arr.numpy()), (Ta.arr.numpy(), Tb.arr.numpy())]
    for x, y in pairs:
        if a.dev.is_cuda:
            # the force and block kernels sum with atomic_add, whose order on a GPU is not fixed: two launches of the same
            # kernel differ in the last bits (CLAIX H100, 24 Nov 2026); on the CPU the order is fixed and the bits are equal
            assert np.allclose(x, y, rtol=1e-12, atol=1e-12 * np.abs(x).max())
        else:
            assert np.array_equal(x, y)
    if profile == "1":
        r = pp.report()["phases"]
        assert r["strains"]["calls"] == 1 and r["strains"]["shadow_calls"] == 1
        assert r["force"]["shadow_calls"] == 1 and r["tangent"]["shadow_calls"] == 1
    else:
        assert pp.report()["phases"] == {}


def test_the_placement_switch(monkeypatch):
    monkeypatch.delenv("FE_DEVICE_PLACE", raising=False); monkeypatch.delenv("FE_DEVICE_LAW", raising=False)
    monkeypatch.delenv("FE_DEVICE_D1", raising=False)
    # the springs (one-sided rows, matched joint, Kx) placeable since 28 Nov 2026, on the host by default until the H100 profile decides
    assert gpl.placement() == dict(law="gpu", rovings="gpu", springs="cpu")    # the GPU-only path, the default since 26 Nov 2026
    monkeypatch.setenv("FE_DEVICE_D1", "1")
    assert gpl.placement() == dict(law="gpu", rovings="cpu", springs="cpu")    # the plain device path of before
    monkeypatch.delenv("FE_DEVICE_D1")
    monkeypatch.setenv("FE_DEVICE_PLACE", "law:cpu,rovings:gpu")
    assert gpl.placement() == dict(law="cpu", rovings="gpu", springs="cpu")
    monkeypatch.setenv("FE_DEVICE_PLACE", "springs:gpu")
    assert gpl.placement() == dict(law="gpu", rovings="gpu", springs="gpu")
    monkeypatch.setenv("FE_DEVICE_PLACE", "strains:cpu")
    with pytest.raises(ValueError):
        gpl.placement()


def test_the_matrix_free_tangent_and_its_product(monkeypatch):
    monkeypatch.setenv("FE_DEVICE_SOLVER", "pcg")
    monkeypatch.setenv("FE_DEVICE_OP", "mf")
    p = small_problem(5)
    op = p["op"]
    Dfix = 1e-3 * op.blocks(reference_Ke(p))
    a = gn.DevicePath(op, p["B"], p["V"], p["W"], p["tets"], Dfix, [], None, log=lambda s: None)
    b = gpl.SolverPath(op, p["B"], p["V"], p["W"], p["tets"], Dfix, [], None, log=lambda s: None)
    sigs = [np.zeros((len(p["tets"]), 6)) for _ in p["B"]]
    _, Ka = a.assemble(sigs, p["D"])
    _, Kb = b.assemble(sigs, p["D"])
    assert Kb.arr is None                                  # matrix-free: no blocks assembled
    Ta = a.tangent(Ka, [])
    Tb = b.tangent(Kb, [])
    x = p["rng"].standard_normal(p["n"])
    assert np.allclose(b.matvec(Tb, x), a.matvec(Ta, x), rtol=1e-11, atol=1e-10)
    Tm = b._materialise(Tb)
    assert np.allclose(Tm.arr.numpy(), Ta.arr.numpy(), rtol=1e-12, atol=1e-12)
