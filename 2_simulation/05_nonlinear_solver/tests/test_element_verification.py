"""Element verification of TET10, Hex20R, Hex20 (3x3x3), Hex20W (wedge), Hex27 and Hex27W (27 Nov 2026): shape functions,
Jacobians, stiffness symmetry and zero-energy modes, displacement and force patch tests, cantilever bending.  The checks are
the functions of outputs/element_verification/verify_elements.py (which writes the full tables); they call the solver's own
element routines.  Some tests pin a known weakness (Hex20R in a row one element across, Hex20W in bending, TET10 curved)
so that a change in it is noticed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outputs" / "element_verification"))
import verify_elements as ve                                                    # noqa: E402

KINDS = list(ve.KINDS)
CASES = ("reference", "distorted", "curved")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", CASES)
def test_shape_functions_and_jacobian(kind, case):
    rng = np.random.default_rng(1)
    X, T = ve.single(kind, case, rng)
    s = ve.shape_checks(kind, X, T, rng)
    assert s["pu"] < 1e-13 and s["sum_dN"] < 1e-12
    assert s["lin_parent"] < 1e-13 and s["quad_parent"] < 1e-13
    assert s["grad_completeness"] < 1e-12
    assert s["dN_fd"] < 1e-7
    if case != "curved":
        assert s["map_vs_corner_map"] < 1e-13                     # straight edges: the map is the corners' (tri)linear map
    assert ve.detJ_gp(kind, X, T).min() > 0


@pytest.mark.parametrize("kind", KINDS)
def test_physical_quadratic_completeness(kind):
    """Complete quadratic fields in x are reproduced on the undistorted element except by the collapsed serendipity wedge
    (Hex20W), which explains its stiffer bending; Hex27 keeps it under a trilinear distortion, Hex20 does not."""
    rng = np.random.default_rng(2)
    X, T = ve.single(kind, "reference", rng)
    q_ref = ve.shape_checks(kind, X, T, rng)["quad_phys"]
    X, T = ve.single(kind, "distorted", rng)
    q_dis = ve.shape_checks(kind, X, T, rng)["quad_phys"]
    if kind == "Hex20W":
        assert q_ref > 1e-2
    else:
        assert q_ref < 1e-12
    if kind in ("TET10", "Hex27", "Hex27W"):
        assert q_dis < 1e-12
    else:
        assert q_dis > 1e-4


#: zero eigenvalues of the free single element (6 rigid-body modes + spurious): Hex20R the 6 modes of 2x2x2 Gauss, the
#: undistorted Hex20W one, the distorted Hex20W none
SINGLE_ZERO = {("Hex20R", "reference"): 12, ("Hex20R", "distorted"): 12, ("Hex20R", "curved"): 12,
               ("Hex20W", "reference"): 7}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", CASES)
def test_single_element_stiffness(kind, case):
    X, T = ve.single(kind, case, np.random.default_rng(3))
    K = ve.eig_report(ve.K_global(kind, X, T))
    assert K["sym"] < 1e-14 and K["psd"]
    assert K["n_zero"] == SINGLE_ZERO.get((kind, case), 6)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", ("lattice2", "plate", "strip", "mh", "fan"))
def test_patch_zero_modes_and_patch_tests(kind, name):
    """Assembled patches: 6 rigid-body modes only; the linear displacement field and the constant stress state exact to
    round-off on straight-edged elements (det J of the MacNeal-Harder patch down to 6e-4)."""
    r = ve.patch_report(kind, name, np.random.default_rng(4))
    if r is None:
        pytest.skip(f"{name} is not built for {kind}")
    assert r["K"]["n_zero"] == 6, r["K"]
    p = r["patch"]
    assert p["detJ_gp_min"] > 0
    for key in ("disp_u_err", "disp_sig_err", "force_u_err", "force_sig_err", "force_reaction_rel"):
        assert p[key] < 1e-10, (key, p[key])


@pytest.mark.parametrize("name, spurious", (("row2", 3), ("row", 5), ("row8", 9)))
def test_hex20r_row_one_element_across_has_communicable_modes(name, spurious):
    """Hex20R in a row one element wide and one thick: n + 1 zero-energy modes beyond the rigid-body ones (n elements);
    two elements across in either direction (plate, strip) remove them.  Hex20 3x3x3 and the Hex20W prism row have none."""
    rng = np.random.default_rng(5)
    assert ve.patch_report("Hex20R", name, rng, tests=False)["K"]["spurious"] == spurious
    for kind in ("Hex20", "Hex20W", "Hex27", "TET10"):
        assert ve.patch_report(kind, name, rng, tests=False)["K"]["spurious"] == 0


@pytest.mark.parametrize("kind", ("Hex20", "Hex27", "Hex27W", "Hex20R", "Hex20W", "TET10"))
def test_curved_patch(kind):
    """Interior mid-edge nodes off the straight edge: Hex20 3x3x3, Hex27 and Hex27W still pass both patch tests; the 2x2x2
    rule (Hex20R, Hex20W) does not integrate the curved element exactly, the force patch test misses by > 1e-5; TET10 takes
    the affine corner Jacobian (elements.jacobians), so its stresses stay exact while the curved mid nodes are treated as if on
    the straight edges (production TET10 meshes are straight-sided, mesh.py Mesh.SecondOrderLinear = 1)."""
    r = ve.patch_report(kind, "lattice2", np.random.default_rng(6), curved=True)["patch"]
    if kind in ("Hex20", "Hex27", "Hex27W"):
        assert max(r["disp_u_err"], r["disp_sig_err"], r["force_u_err"], r["force_sig_err"]) < 1e-10
    elif kind in ("Hex20R", "Hex20W"):
        assert r["force_sig_err"] > 1e-5
    else:
        assert r["disp_sig_err"] < 1e-10 and r["disp_u_err"] > 1e-4


#: w / (Euler-Bernoulli + Timoshenko) of the 20 x 4 x 1 cantilever (L 500, b 100, t 15 mm) at nu = 0.2, as measured on
#: 27 Nov 2026 (outputs/element_verification/element_verification.md); Hex20W = a prism mesh of wedges, about 6 % stiff
CANTILEVER = {"TET10": 0.9892, "Hex20R": 0.9899, "Hex20": 0.9896, "Hex20W": 0.9345, "Hex27": 0.9911, "Hex27W": 0.9913}


@pytest.mark.parametrize("kind", KINDS)
def test_cantilever_one_element_through_thickness(kind):
    r = ve.cantilever(kind, 20, 4, 1, 0.2)
    assert abs(r["ratio_timo"] - CANTILEVER[kind]) < 1e-3, r["ratio_timo"]
