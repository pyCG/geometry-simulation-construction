"""The closed-form eigen-decomposition of symmetric 3 x 3 tensors (fesolver/eig3.py, FE_EIG=closed) against numpy.linalg.eigh: the
eigenvalues to 1e-10 of the largest one, the eigenvectors through their projectors (n n^T of a simple eigenvalue, the projector onto the
eigenspace of a repeated or a near-repeated one, since there the vectors are defined only up to a rotation), on random, double, triple and
near-degenerate tensors and on the strain tensors of a cracking C2 path."""
import numpy as np
import pytest

from fesolver import eig3

TOL = 1e-10


def rotations(n, rng):
    Q, R = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    return Q * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]


def with_values(lam, rng, shift=0.0):
    """Q diag(lam) Q^T with random rotations Q, plus shift I."""
    Q = rotations(len(lam), rng)
    return np.einsum("nik,nk,njk->nij", Q, lam, Q) + shift * np.eye(3)


def cases():
    rng = np.random.default_rng(11); n = 4000; out = {}
    G = rng.normal(size=(n, 3, 3)); out["random"] = 0.5 * (G + G.transpose(0, 2, 1))
    G = rng.normal(size=(n, 3, 3)) * 10.0 ** rng.uniform(-6, 3, (n, 1, 1)); out["random scaled"] = 0.5 * (G + G.transpose(0, 2, 1))
    a, b = rng.normal(size=(2, n))
    out["double"] = with_values(np.stack([a, a, b], 1), rng)
    out["double, the larger"] = with_values(np.stack([b - np.abs(a), b, b], 1), rng)
    out["triple"] = with_values(np.stack([a, a, a], 1), rng)
    out["triple, diagonal"] = a[:, None, None] * np.eye(3)
    out["zero"] = np.zeros((10, 3, 3))
    for e in (1e-4, 1e-7, 1e-10, 1e-13):
        out["near double %g" % e] = with_values(np.stack([a, a * (1 + e) + e, b], 1), rng)
        out["near triple %g" % e] = with_values(np.stack([a, a + e * b, a - e * np.abs(b)], 1), rng)
    out["shifted deviator"] = with_values(rng.normal(size=(n, 3)) * 1e-3, rng, shift=5.0)
    D = np.zeros((n, 3, 3)); D[:, 0, 0] = a; D[:, 1, 1] = b; D[:, 2, 2] = a              # already diagonal, with a double value
    out["diagonal double"] = D
    U = np.zeros((n, 3, 3)); U[:, 0, 0] = np.abs(a); U[:, 1, 1] = U[:, 2, 2] = -0.2 * np.abs(a); U[:, 0, 1] = U[:, 1, 0] = 1e-9 * b
    out["uniaxial strain, near double"] = U                                             # the lateral pair of uniaxial stress
    return out


def projectors_agree(A, w0, V0, w1, V1, gap):
    """The projectors onto the clusters of eigenvalues (neighbours closer than gap |A|), numpy against closed form; the largest difference."""
    worst = 0.0
    for i in range(len(A)):
        s = max(np.abs(w0[i]).max(), 1e-300); k = 0
        while k < 3:
            j = k
            while j < 2 and w0[i, j + 1] - w0[i, j] <= gap * s:
                j += 1
            P0 = V0[i][:, k:j + 1] @ V0[i][:, k:j + 1].T; P1 = V1[i][:, k:j + 1] @ V1[i][:, k:j + 1].T
            # the error of either decomposition is eps |A| / (distance to the other eigenvalues)
            sep = min([w0[i, k] - w0[i, k - 1]] if k > 0 else [np.inf]) ; sep = min(sep, w0[i, j + 1] - w0[i, j] if j < 2 else np.inf)
            bound = 1e-14 * s / sep if np.isfinite(sep) else 0.0
            worst = max(worst, np.abs(P0 - P1).max() / max(1.0, bound / TOL))
            k = j + 1
    return worst


@pytest.mark.parametrize("name", list(cases()))
def test_eigen(name):
    A = cases()[name]
    w0, V0 = np.linalg.eigh(A); w1, V1 = eig3.eigh(A)
    scale = np.maximum(np.abs(w0).max(1), 1e-300)
    assert (np.abs(w1 - w0).max(1) / scale).max() <= TOL, name
    assert np.all(np.diff(w1, axis=1) >= 0.0)
    assert np.abs(np.einsum("nki,nkj->nij", V1, V1) - np.eye(3)).max() <= 1e-12            # orthonormal
    assert np.abs(np.einsum("nik,nk,njk->nij", V1, w1, V1) - A).max(axis=(1, 2)).max() <= 1e-12 * scale.max()   # reconstructs A
    assert projectors_agree(A, w0, V0, w1, V1, gap=1e-6) <= TOL, name
    assert np.abs(eig3.eigvalsh(A) - w1).max() == 0.0


def test_shapes():
    A = cases()["random"][:24].reshape(2, 12, 3, 3)
    w, V = eig3.eigh(A)
    assert w.shape == (2, 12, 3) and V.shape == (2, 12, 3, 3) and eig3.eigvalsh(A).shape == (2, 12, 3)
    assert eig3.eigh(np.zeros((0, 3, 3)))[0].shape == (0, 3)


def test_strain_tensors_of_c2():
    """The strain tensors of the random C2 paths of test_fe_kernels, pure-bending-like ones included (a degenerate transverse pair)."""
    from test_fe_kernels import paths
    E = paths(2000, 12, 4e-3, 3).reshape(-1, 6)
    T = np.zeros((len(E), 3, 3)); T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = E[:, 0], E[:, 1], E[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = 0.5 * E[:, 3]; T[:, 1, 2] = T[:, 2, 1] = 0.5 * E[:, 4]; T[:, 0, 2] = T[:, 2, 0] = 0.5 * E[:, 5]
    B = np.zeros((500, 3, 3)); B[:, 0, 0] = np.linspace(-1e-3, 1e-3, 500); B[:, 1, 1] = B[:, 2, 2] = -0.2 * B[:, 0, 0]
    A = np.concatenate([T, B])
    w0, V0 = np.linalg.eigh(A); w1, V1 = eig3.eigh(A)
    scale = np.maximum(np.abs(w0).max(1), 1e-300)
    assert (np.abs(w1 - w0).max(1) / scale).max() <= TOL
    assert projectors_agree(A, w0, V0, w1, V1, gap=1e-6) <= TOL


def test_switch():
    """FE_EIG=numpy (the default) leaves the laws on numpy.linalg.eigh."""
    import os
    assert eig3.CLOSED == (os.environ.get("FE_EIG", "numpy") == "closed")
