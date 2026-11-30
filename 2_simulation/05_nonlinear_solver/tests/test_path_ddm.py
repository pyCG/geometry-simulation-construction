"""Path DDM (fesolver/path_ddm.py) on a small M7 Hex27 bar against central differences of whole runs (user, 29 Nov 2026: "focus on
the M7"): a bar 4 x 1 x 1 Hex27 (100 x 25 x 25 mm), clamped at x = 0 (x held, y/z held at one node), the end x = L pulled by w into
the softening branch, the bar's length and depth following p through a curved map X(p); the consistent tangent at a tight tolerance.
dF/dp along the path equals the central differences of runs at p0 (1 +- d) to the FD truncation (d and d/2 agree)."""
import numpy as np
import pytest
import scipy.sparse as sp

from fesolver import hex27 as hx
from fesolver import microplane as mpl
from fesolver import path_ddm as pd

FIT = dict(k1=0.0008205581718098334, c17=0.17710697532420644, h0=10.428307997511467)   # the WB1.0 concrete at the band 20 mm
L0, B0 = 100.0, 25.0
X0, HEX = hx.box_mesh(L0, B0, B0, 4, 1, 1)
W = 0.1
KW = dict(n_steps=20, max_iter=30, tol=1e-9, update_tangent=True, implicit=True, ls="crisfield", tangent="consistent",
          consistent_opts=dict(reg=0.0, max_iter=30), stop_factor=None)


def X_of(p):
    s = p / L0
    X = X0.copy()
    X[:, 0] = X0[:, 0] * (1 + (s ** 2 - 1) * X0[:, 0] / L0)
    X[:, 2] = X0[:, 2] * (0.6 + 0.4 * s)
    return X


def problem(p):
    X = X_of(p); n = 3 * len(X)
    clamp = np.flatnonzero(X0[:, 0] < 1e-9); end = np.flatnonzero(X0[:, 0] > L0 - 1e-9)
    corner = int(clamp[np.argmin(X0[clamp, 1] + X0[clamp, 2])])
    fixed = set((3 * clamp).tolist()) | {3 * corner + 1, 3 * corner + 2}
    c2 = int(clamp[np.argmin(-X0[clamp, 1] + X0[clamp, 2])])
    fixed |= {3 * c2 + 2}
    pres = (3 * end).tolist()
    con = np.array(sorted(fixed | set(pres)))
    free = np.setdiff1d(np.arange(n), con)
    T = sp.csr_matrix((np.ones(len(free)), (free, np.arange(len(free)))), shape=(n, len(free)))
    g = np.zeros(n); g[pres] = W
    mat = mpl.M7(E=24000.0, nu=0.2, fc=68.2, **FIT)

    def reaction(f, lam):
        return float(f[pres].sum())
    return pd.Problem(X, HEX, mat, T, g, reaction=reaction, solve_kw=KW)


def curve(p):
    P = problem(p)
    path = pd.base_path(P, log=lambda s: None)
    return P, path, np.array([s["F"] for s in path["steps"]]), np.array([s["resid"] for s in path["steps"]])


def test_path_ddm_equals_fd():
    p0 = L0
    P0, path, F0, r0 = curve(p0)
    assert F0.max() > 1.5 * F0[-1] and r0.max() < 1e-8                 # past the peak, every step converged tightly
    eps = 1e-6
    dd = pd.path_sensitivity(P0, problem(p0 * (1 + eps)), problem(p0 * (1 - eps)), 2 * eps * p0, path, log=lambda s: None)
    D = np.array([d["dF"] for d in dd])
    fd = {}
    for d in (1e-3, 5e-4):
        Fa = curve(p0 * (1 + d))[2]; Fb = curve(p0 * (1 - d))[2]
        fd[d] = (Fa - Fb) / (2 * d * p0)
    sc = np.abs(fd[5e-4]).max()
    rich = (4 * fd[5e-4] - fd[1e-3]) / 3
    assert np.abs(fd[1e-3] - fd[5e-4]).max() / sc < 1e-5                 # the FD itself resolved
    assert np.abs(D - rich).max() / sc < 1e-5                            # measured 1.0e-7 (29 Nov 2026)
