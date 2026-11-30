"""V10 steel beams against Euler-Bernoulli and Timoshenko, V11 locking, V12 spurious modes (see beam_validation.py)."""
import numpy as np

from beam_validation import cantilever, element_eigenvalues, simply_supported


def test_v10_steel_cantilever_and_stress():
    """Tip deflection of a steel cantilever against Timoshenko with Cowper's kappa and the bending stress at midspan against M c / I."""
    r = cantilever(400.0, 20.0, 20.0, 1000.0, 10.0)                      # L/h = 20, two elements through the depth
    assert abs(r["err_t"]) < 0.01 and abs(r["err_eb"]) < 0.01            # within 1 % of both beam theories
    assert abs(r["err_sig"]) < 0.005                                      # bending stress within 0.5 %
    assert np.allclose(r["R"], [0, 0, 1000.0], atol=1e-6)                # the clamp carries the load


def test_v10_simply_supported_knife_edges():
    """Uniformly loaded steel beam on two knife-edge supports (pinned and roller edges) against Timoshenko."""
    r = simply_supported(400.0, 20.0, 20.0, 0.1, 20.0)
    assert abs(r["err_t"]) < 0.005 and abs(r["err_eb"]) < 0.01
    assert abs(r["R"][2] / r["F"] - 1) < 1e-9                             # the two lines carry the whole load


def test_v11_no_shear_locking():
    """A slender beam (L/h = 40) with one ten-node tetrahedron through the depth stays within 1 % of Timoshenko."""
    r = cantilever(800.0, 20.0, 20.0, 1000.0, 20.0, mid_stress=False)
    assert abs(r["err_t"]) < 0.01 and abs(r["err_eb"]) < 0.01


def test_v11_volumetric_locking_is_mild_and_converges():
    """Near-incompressible (nu = 0.499): the quadratic tetrahedra lock mildly, the error shrinks with refinement.

    Since 27 Nov 2026 the TET10 mesh is the structured one of the swept mesher (meshgen.box_mesh: Hex20 box, six tetrahedra per
    hexahedron) instead of Gmsh's unstructured one; measured then: -11.3 % at one element through the depth (l_e 20), -5.0 % at two,
    -3.4 % at four, and -1.07 % / -0.85 % at nu = 0.3 with two / four through the depth (the gates of the Gmsh mesh were -8 % / -5 %
    / 1 % at l_e 10). The same element; the regular split is a little stiffer at one element through the depth."""
    coarse = cantilever(200.0, 20.0, 20.0, 1000.0, 20.0, nu=0.499, mid_stress=False)
    fine = cantilever(200.0, 20.0, 20.0, 1000.0, 10.0, nu=0.499, mid_stress=False)
    assert -0.12 < coarse["err_t"] < 0 and -0.05 < fine["err_t"] < 0        # too stiff, by a few percent
    assert abs(fine["err_t"]) < 0.7 * abs(coarse["err_t"])                 # and converging
    ref = cantilever(200.0, 20.0, 20.0, 1000.0, 5.0, nu=0.3, mid_stress=False)
    assert abs(ref["err_t"]) < 0.01                                        # no such offset at nu = 0.3


def test_v12_no_spurious_modes():
    """One element stiffness has exactly the six rigid-body zero eigenvalues (full integration, no hourglassing)."""
    for distorted in (False, True):
        w = element_eigenvalues(distorted)
        assert len(w) == 30 and int(np.sum(w < 1e-9 * w.max())) == 6 and np.sort(w)[6] > 1e-4 * w.max()


def test_v13_calibration_record_cantilever():
    """The cantilever strip with the WB1.0 calibration record: stiffness as the rule of mixtures states,
    the solver's cracking load a lower bound set by the stress concentration of the clamped face."""
    from beam_validation import calibration_cantilever, calibration_record
    rec = calibration_record()
    plain = calibration_cantilever(0.5, textile=False, rec=rec)
    coarse, fine = calibration_cantilever(1.0, textile=True, rec=rec), calibration_cantilever(0.5, textile=True, rec=rec)
    assert fine["E"] > plain["E"] == rec["E_c"] and 0.01 < fine["V_f"] < 0.02                  # textile raises the modulus
    for r in (plain, coarse, fine):
        assert abs(r["err_t"]) < 0.01 and abs(r["err_sig"]) < 0.005                             # deflection and stress at L/2
    assert 0.8 < fine["F_cr_ratio"] < coarse["F_cr_ratio"] < 1.0                                # cracking load below f_ct W / L, falling with refinement
    assert abs(fine["F_cr_fe"] - plain["F_cr_fe"]) < 1e-6 * plain["F_cr_fe"]                    # the stress, hence F_cr, does not depend on E


def test_v14_patch_strains_exact():
    """Uniform traction on a block: every strain component at the Gauss points and the nodes, and the
    principal strains, equal the closed form to rounding (eps_xx = sigma/E, eps_yy = eps_zz = -nu eps_xx)."""
    from beam_validation import patch_strains
    r = patch_strains()
    assert r["gauss_err"] < 1e-15 and r["nodal_err"] < 1e-15 and r["e1_err"] < 1e-15 and r["e3_err"] < 1e-15


def test_v15_cantilever_stresses_and_strains():
    """Steel cantilever at x = L/2 against beam theory: bending stress and strains pointwise through the depth,
    Poisson's ratio from the strains, the shear parabola at the Gauss points, principal and von Mises on the top fibre."""
    from beam_validation import stress_strain_profiles
    r = stress_strain_profiles(l_e=10.0)                                                 # two elements through the depth
    assert abs(r["sxx_ratio"] - 1) < 0.005 and r["sxx_rms"] < 0.01                       # sigma_xx = M z'/I
    assert abs(r["exx_ratio"] - 1) < 0.005 and abs(r["eyy_ratio"] - 1) < 0.005            # eps_xx = sigma/E, eps_yy = -nu eps_xx
    assert abs(r["poisson_fe"] - r["nu"]) < 0.005                                          # nu recovered from the strains
    assert abs(r["txz_gauss_ratio"] - 1) < 0.02 and r["txz_gauss_rms"] < 0.10              # Jourawski at the Gauss points (width variation in the RMS)
    # nodal recovery, width mean: 1.073 at l_e 10 (1.046 at l_e 5) on the structured TET10 of the swept mesher since 27 Nov 2026
    # (the Gauss-point shear above stays exact, 0.9994: the extrapolation to the nodes of the regular split is what moves)
    assert abs(r["txz_mean_ratio"] - 1) < 0.08
    assert abs(r["s1_top_ratio"] - 1) < 0.005 and abs(r["vm_top_ratio"] - 1) < 0.005      # sigma_1 = sigma_vM = M c/I on the top fibre
