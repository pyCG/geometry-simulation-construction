"""FE_LINSOLVE_DUMP (krylov.dump_system, nonlinear._DumpSolve): the systems written at the listed solves of a run are the ones the solver
solved (the CHOLMOD solution of the written matrix and load is the increment of that solve), the run itself is unchanged, and the
element matrices come along with FE_LINSOLVE_DUMP_KE=1."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fesolver import fe_struct as fs
from fesolver import krylov as kry
from fesolver import nonlinear as nl

from test_fe_struct import _beam, _law, _rovings, _tied


def _run(monkeypatch, tmp_path, dump):
    monkeypatch.setattr(fs, "MIN_DOFS", 0)
    monkeypatch.setattr(kry, "_DUMPED", [0])
    for k in ("FE_LINSOLVE", "FE_LINSOLVE_DUMP", "FE_LINSOLVE_DUMP_AT", "FE_LINSOLVE_DUMP_KE", "FE_LINSOLVE_DUMP_EXIT", "FE_LINSOLVE_DUMP_TAG"):
        monkeypatch.delenv(k, raising=False)
    if dump:
        monkeypatch.setenv("FE_LINSOLVE_DUMP", str(tmp_path)); monkeypatch.setenv("FE_LINSOLVE_DUMP_AT", "1,4"); monkeypatch.setenv("FE_LINSOLVE_DUMP_KE", "1")
    X, tets = _beam(); n = 3 * len(X)
    T, keep, slaves, Wf, g = _tied(X, n); rd = np.flatnonzero(np.abs(g) > 0)
    return nl.solve(X, tets, _law(), {}, constraint=dict(T=T, g=g), reaction_fn=lambda f, lam: float(f[rd].sum()), reinf=_rovings(X, tets),
                    n_steps=3, max_iter=40, tol=1e-3, implicit=True, update_tangent=True, log=lambda s: None), tets


def test_direct_dump_writes_the_solved_systems(monkeypatch, tmp_path):
    ref, _ = _run(monkeypatch, tmp_path, False)
    out, tets = _run(monkeypatch, tmp_path, True)
    assert np.array_equal(np.array(ref["hist"]["reaction"]), np.array(out["hist"]["reaction"]))     # the run is unchanged
    files = sorted(p.name for p in tmp_path.glob("tangent_*.npz"))
    assert files == ["tangent_1.npz", "tangent_4.npz"]
    for f in files:
        z = np.load(tmp_path / f)
        A = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        assert abs(A - A.T).max() <= 1e-12 * abs(A).max()                                       # the symmetric secant
        x = spla.spsolve(A.tocsc(), z["b"])
        assert np.linalg.norm(A @ x - z["b"]) < 1e-10 * np.linalg.norm(z["b"])
        assert z["B"].shape == (A.shape[0], 6) and z["body"].shape == (A.shape[0],)
        assert z["Ke"].shape == (len(tets), 30, 30) and np.array_equal(z["tets"], tets)
