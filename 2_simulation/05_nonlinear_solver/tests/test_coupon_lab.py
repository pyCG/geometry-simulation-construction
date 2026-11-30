"""The compression envelope of M7, the tension stiffening of both laws, the shell's sigma_z, the jobs of the coupons and the transfer of a record to the page."""
import base64
import gzip
import json

import numpy as np
import pytest

from fesolver import coupon_html as ch, coupon_jobs as cj, coupon_lab as cl, microplane as mpl, nonlinear as nl, shell
from fesolver.cementitious2 import Cementitious2, hordijk


def drive(mat, free, h=26.4, top=14e-3):
    st = mpl.new_state_m7(1); hh = np.array([h]); out = []
    for ex in -np.linspace(0, top, 71)[1:]:
        e = np.zeros((1, 6)); e[0, 0] = ex
        for _ in range(60 if free else 0):
            s, D, _n = mpl.response_m7(e, st, mat, hh)
            r = -s[0, free]
            if np.abs(r).max() < 1e-4 * max(abs(s[0, 0]), 1.0):
                break
            e[0, free] += np.linalg.solve(D[0][np.ix_(free, free)], r)
        s, _, st = mpl.response_m7(e, st, mat, hh); out.append(s[0, 0])
    return np.array(out)


@pytest.mark.parametrize("free", [[1, 2], [2], []])
def test_m7_stays_within_f_c_in_every_state(free):
    mat = mpl.M7(E=33500.0, nu=0.2, fc=89.5, k1=0.000273, c17=0.543, h0=99.0, cap_fc=89.5)
    s = drive(mat, free)
    assert s.min() >= -89.5 * 1.0001
    assert s[-1] > s.min()                                # and it softens past the peak


def test_without_the_envelope_m7_is_as_it_was():
    s = drive(mpl.M7(E=33500.0, nu=0.2, fc=89.5, k1=0.000273, c17=0.543, h0=99.0), [])
    assert s.min() < -300.0


def test_tension_stiffening_floor_of_cementitious2():
    m = Cementitious2(E=33500.0, nu=0.2, ft=5.5, fc=-89.5, Gf=0.156, fc0=-70.0, eps_cp=-0.002, wd=-0.5, c_ts=0.25)
    assert float(hordijk(np.array([50.0]), m)[0]) == pytest.approx(0.25)
    m0 = Cementitious2(E=33500.0, nu=0.2, ft=5.5, fc=-89.5, Gf=0.156, fc0=-70.0, eps_cp=-0.002, wd=-0.5)
    assert float(hordijk(np.array([50.0]), m0)[0]) == 0.0


def test_enhanced_wedge_has_no_thickness_stress_in_elastic_bending():
    """A plate bent about y by nodal displacements: sigma_z vanishes along the fibres with the enhancement, it does not without it."""
    m = shell.plate(np.linspace(0, 60, 3), np.linspace(0, 50, 3), 15.0); X, E = m.nodes, m.tets; mat = Cementitious2(E=33500.0, nu=0.2, ft=500.0, fc=-500.0, Gf=10.0, fc0=-400.0, eps_cp=-0.002, wd=-0.5, band="volume")
    kappa = 1e-5; u = np.c_[-kappa * X[:, 0] * (X[:, 2] - 7.5), np.zeros(len(X)), 0.5 * kappa * X[:, 0] ** 2].ravel(); Lt = nl.element_bands(X, E)
    out = {}
    for rule in ("3x9s", "3x9se"):
        B, V, W = nl._gp_B(X, E, rule); st = nl.new_state(len(E), len(B), mat)
        if rule.endswith("e"):
            st["ez"] = np.zeros((len(E), len(B)))
        out[rule] = np.abs(nl.internal_and_tangent(X, E, u, mat, Lt, B, V, W=W, want_K=False, state=st)[2][:, :, 2]).max()
    assert out["3x9s"] > 0.2 and out["3x9se"] < 0.03


def test_the_same_input_is_the_same_job():
    a = dict(law="c2", element="w12s9e", f_t=5.5); b = dict(a, f_t="5.5")
    assert cj.job_id(a) == cj.job_id(b) == cj.job_id(cj._clean(a))        # the id does not depend on the path that led to it
    assert cj.job_id(a) != cj.job_id(dict(a, f_t=5.6)) and cj.job_id(a) != cj.job_id(dict(a, law="m7"))
    with pytest.raises(ValueError):
        cj.job_id(dict(a, law="steel"))


def test_a_record_reaches_the_page_whole(tmp_path, monkeypatch):
    monkeypatch.setattr(cj, "JOBS", tmp_path); d = tmp_path / "j1"; d.mkdir()
    (d / "job.json").write_text(json.dumps(cj.DEFAULTS)); cj._status(d, state="done", percent=100.0, stage="done", created=1.0, seconds=2.0)
    rec = json.dumps(dict(cases=list(range(200000)))); (d / "bending_results.json").write_text(rec)
    w = cl.CouponLab(); sent = []; monkeypatch.setattr(w, "send", lambda m, *a, **k: sent.append(m)); w.PART = 20000
    w._handle(w, dict(id=7, path="/results", body=dict(id="j1", kind="bending")), [])
    assert len(sent) > 1 and all(m["parts"] == len(sent) for m in sent)
    assert gzip.decompress(base64.b64decode("".join(m["data"] for m in sent))).decode() == rec
    sent.clear(); w._handle(w, dict(id=8, path="/jobs", body={}), [])
    assert sent[0]["status"] == 200 and sent[0]["json"]["jobs"][0]["id"] == "j1" and "w12s9e" in sent[0]["json"]["elements"]
    sent.clear(); w._handle(w, dict(id=9, path="/results", body=dict(id="none", kind="bending")), [])
    assert sent[0]["status"] == 500


def test_a_curve_ends_at_the_last_converged_step():
    assert ch.last_step([0.01, 0.8, 0.02, 0.01]) == 4                     # one oscillating crack in between
    assert ch.last_step([0.01, 0.05, 0.9, 0.7, 0.6]) == 2                 # no equilibrium to the end of the run
    assert ch.last_step([0.9, 0.8]) == 0


def test_cracked_concrete_loses_compressive_strength_in_m7():
    base = dict(E=33500.0, nu=0.2, fc=89.5, k1=0.000273, c17=0.543, h0=99.0, cap_fc=89.5)
    st = mpl.new_state_m7(1); e = np.array([[-4e-3, 8e-3, 0, 0, 0, 0]]); hh = np.array([26.4])
    full = mpl.response_m7(e, st, mpl.M7(**base), hh, want_D=False)[0]; red = mpl.response_m7(e, st, mpl.M7(**base, cap_red=0.2), hh, want_D=False)[0]
    assert abs(red[0, 0]) < 0.6 * abs(full[0, 0])


def test_a_record_has_the_rovings_and_cracks_of_every_step():
    """A run on the disk: the loop variables of the record once cut the rovings and the cracks to the piece count of the last bar."""
    jobs = [d for d in cj.JOBS.glob("*") if (d / "bending_snapshots.npz").exists()] if cj.JOBS.exists() else []
    if not jobs:
        pytest.skip("no job on the disk")
    r = ch.results(sorted(jobs, key=lambda d: (d / "bending_snapshots.npz").stat().st_size)[0] / "bending.json")
    n = len(r.cases)
    assert n > 9 and len(r.meta["rovings"]["du"]) == n and len(r.meta["rovings"]["sig"]) == n and len(r.meta["rovings"]["eps"]) == n and (r.meta["section"] is None or len(r.meta["section"]["eps"]) == n) and len(r.meta["cracks"]["steps"]) == n


def test_page_holds_contexts_only_for_views_that_draw():
    """A browser keeps 16 WebGL contexts per page and all outputs of a notebook share one: one renderer per page, made at the first draw, the views copy its picture."""
    from fesolver.explorer import EXPLORER_JS
    i = EXPLORER_JS.index("function gl()"); assert EXPLORER_JS.count("new THREE.WebGLRenderer") == 1 and "window.__gl = new THREE.WebGLRenderer" in EXPLORER_JS[i:] and 'getContext("2d").drawImage' in EXPLORER_JS
    assert "ro.disconnect()" in EXPLORER_JS, "a new mount stops the observers of the one before"


def test_last_click_wins_on_the_job_page():
    from fesolver.coupon_lab import LAB_JS
    assert "me !== L.last" in LAB_JS and "L.records" in LAB_JS


def test_composite_holds_the_force_and_the_moment_of_the_rovings():
    """Over the depth of a section the rovings' part of the composite gives back their force and moment, wherever the textile lies; at mid-depth it is uniform."""
    from fesolver.coupon_html import composite, share
    b, h, L, A = 100.0, 15.0, 300.0, 1.85
    X = np.array([[-150.0, -50.0, 0.0], [150.0, 50.0, h]])
    for z_r in (1.0, 7.5, 14.0):
        ys = (-25.0, 25.0); x = np.linspace(-150.0, 150.0, 31)
        x0 = np.array([[a, y, z_r, c, y, z_r] for y in ys for a, c in zip(x[:-1], x[1:])]); mid = 0.5 * (x[:-1] + x[1:])
        sig = np.array([np.r_[400.0 + mid, 400.0 + mid]])                                             # (step, pieces): varies along the line
        z = np.linspace(0.0, h, 2001); at = np.c_[np.full(len(z), 30.0), np.zeros(len(z)), z]
        s, m = share(X, x0, np.full(len(x0), A), sig, at); c = composite(np.zeros((len(z), 6)), s[0], m[0], z, h / 2.0, h)
        F = 2 * A * (400.0 + 30.0)
        assert np.trapezoid(c[:, 0], z) * b == pytest.approx(F, rel=1e-6)
        assert np.trapezoid(c[:, 0] * (z - h / 2.0), z) * b == pytest.approx(F * (z_r - h / 2.0), rel=1e-5, abs=1e-6)
        assert np.ptp(c[:, 0]) < 1e-9 if z_r == 7.5 else np.ptp(c[:, 0]) > 1.0


def test_composite_of_the_tension_coupon_is_force_over_area():
    """A record against its own reaction: in tension the composite is F / A_c at every step, the concrete alone is not."""
    from fesolver import coupon_html as ch, coupon_jobs as cj
    d = cj.JOBS / "c2_w12s9e_338d25183a"
    if not (d / "tension_snapshots.npz").exists():
        pytest.skip("the job is not on this machine")
    r = ch.results(d / "tension.json"); X = r.nodes; mid = np.abs(X[:, 0]) < 100.0
    for C in r.cases[1:]:
        F = 1e3 * next(q["value"] for q in C.scalars if q["name"] == "F")
        assert np.asarray(C.fields["sigma_x_comp"]["values"])[mid] == pytest.approx(F / 1500.0, rel=2e-3, abs=2e-3)


def test_page_has_a_window_for_the_cracks_and_the_composite_switch():
    from fesolver.explorer import EXPLORER_BODY, EXPLORER_JS
    assert 'id="x_secchart"' in EXPLORER_BODY and "secChart();" in EXPLORER_JS and 'id="x_stchart"' in EXPLORER_BODY and "stChart();" in EXPLORER_JS and 'id="x_cr3"' in EXPLORER_BODY and 'id="x_crchart"' in EXPLORER_BODY and 'id="x_pk"' in EXPLORER_BODY and 'id="x_cmin"' in EXPLORER_BODY
    assert "makeViewer($(\"cr3\"), true)" in EXPLORER_JS and "drawCracks(Xd)" in EXPLORER_JS and "for (const V_ of [main, rvv, crv])" in EXPLORER_JS


def test_section_strain_meets_the_rovings_at_the_centre():
    """Perfect bond: at the height of the textile the concrete of the section window has the strain of the rovings there, and the section stays about plane."""
    from fesolver import coupon_html as ch, coupon_jobs as cj
    d = cj.JOBS / "c2_w12s9e_338d25183a"
    if not (d / "bending_snapshots.npz").exists():
        pytest.skip("the job is not on this machine")
    m = ch.results(d / "bending.json").meta; S, Rv = m["section"], m["rovings"]; x, z = np.array(S["x"]), np.array(S["z"]); x0 = np.array(Rv["x0"]); warp = np.array(Rv["line"]) >= 0
    at = warp & (x0[:, 0] <= 0.0) & (x0[:, 3] >= 0.0); i0 = int(np.argmin(np.abs(x)))
    for i, resid in zip(range(len(S["eps"])), m["curve"]["resid"]):
        if resid > 0.05 or m["curve"]["w"][i] < 2.0:
            continue
        e = np.array(S["eps"][i])[:, i0]; rov = np.array(Rv["eps"][i])[at].mean()
        assert np.interp(7.5, z, e) == pytest.approx(rov, rel=0.08, abs=0.15)
        assert np.abs(e - np.polyval(np.polyfit(z, e, 1), z)).max() < 0.05 * np.ptp(e) + 0.1
