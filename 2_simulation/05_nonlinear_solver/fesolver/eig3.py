"""Closed-form eigen-decomposition of batches of symmetric 3 x 3 tensors (GPU plan D4, PhD/15_GPU_FEM/docs/nvidia_workflow.tex).

The crack frames of Cementitious2 and the principal values of the envelopes of M7 call numpy.linalg.eigh on (n, 3, 3) batches: LAPACK
once per tensor through the gufunc loop, about 8 % of a bolted C2 run. Here one compiled pass over the batch:

* eigenvalues by the trigonometric method (Smith 1961, Commun. ACM 4(4) 168): with m = tr(A)/3, B = A - m I, p^2 = |B|^2/6 and
  r = det(B/p)/2, the shifted eigenvalues are 2 p cos(phi + 2 pi k/3), phi = acos(r)/3;
* eigenvectors analytically as the largest cross product of two rows of B - mu I (Kopp 2008, Int. J. Mod. Phys. C 19(3) 523,
  "dsyevv3"), for the largest and the smallest eigenvalue, the middle one their cross product;
* the hybrid of Kopp: where the method loses accuracy, the cyclic Jacobi method on that tensor instead (Kopp's "dsyevj3", which is
  accurate to round-off of |A| in every case). That is where two eigenvalues come close, 1 - |r| < R_JACOBI (the acos and the cross
  products both lose digits as the gap closes; their error grows as eps |A| / (1 - |r|)), and where p = 0 (three equal values).

Ascending eigenvalues and the eigenvectors as columns, as numpy.linalg.eigh. Eigenvectors are defined up to their sign, and within a
repeated eigenvalue up to a rotation of the eigenspace: tests/test_eig3.py compares projectors.

FE_EIG=closed routes the eigen calls of the laws here (eigh_switch, eigvalsh_switch); FE_EIG=numpy (the default) keeps numpy."""
import os
import numpy as np
from numba import njit, prange

CLOSED = os.environ.get("FE_EIG", "numpy") == "closed"
R_JACOBI = 1e-4             # 1 - |r| below this: Jacobi (the closed form keeps ~ eps / (1 - |r|) <= 2e-12 relative above it)
_TWO_PI_3 = 2.0 * np.pi / 3.0


@njit(cache=True, inline="always")
def _jacobi(a00, a01, a02, a11, a12, a22, w, V, i):
    """Cyclic Jacobi on one symmetric 3 x 3 (Kopp's dsyevj3): w[i] the eigenvalues, V[i] the eigenvectors as columns, unsorted."""
    A = np.empty((3, 3)); Q = np.zeros((3, 3))
    A[0, 0] = a00; A[0, 1] = a01; A[0, 2] = a02; A[1, 0] = a01; A[1, 1] = a11; A[1, 2] = a12; A[2, 0] = a02; A[2, 1] = a12; A[2, 2] = a22
    Q[0, 0] = 1.0; Q[1, 1] = 1.0; Q[2, 2] = 1.0
    for sweep in range(50):
        so = abs(A[0, 1]) + abs(A[0, 2]) + abs(A[1, 2])
        if so == 0.0:
            break
        thresh = 0.2 * so / 9.0 if sweep < 3 else 0.0
        for pq in range(3):
            p = 0 if pq < 2 else 1
            q = pq + 1 if pq < 2 else 2
            apq = A[p, q]
            g = 100.0 * abs(apq)
            if sweep > 3 and abs(A[p, p]) + g == abs(A[p, p]) and abs(A[q, q]) + g == abs(A[q, q]):
                A[p, q] = 0.0; A[q, p] = 0.0
                continue
            if abs(apq) <= thresh or apq == 0.0:
                continue
            h = A[q, q] - A[p, p]
            if abs(h) + g == abs(h):
                t = apq / h
            else:
                theta = 0.5 * h / apq
                t = 1.0 / (abs(theta) + np.sqrt(1.0 + theta * theta))
                if theta < 0.0:
                    t = -t
            c = 1.0 / np.sqrt(1.0 + t * t); s = t * c; tau = s / (1.0 + c)
            A[p, p] -= t * apq; A[q, q] += t * apq; A[p, q] = 0.0; A[q, p] = 0.0
            for r in range(3):
                if r != p and r != q:
                    arp = A[r, p]; arq = A[r, q]
                    A[r, p] = arp - s * (arq + tau * arp); A[p, r] = A[r, p]
                    A[r, q] = arq + s * (arp - tau * arq); A[q, r] = A[r, q]
            for r in range(3):
                qrp = Q[r, p]; qrq = Q[r, q]
                Q[r, p] = qrp - s * (qrq + tau * qrp)
                Q[r, q] = qrq + s * (qrp - tau * qrq)
    for k in range(3):
        w[i, k] = A[k, k]
        for r in range(3):
            V[i, r, k] = Q[r, k]


@njit(cache=True, inline="always")
def _vector(b00, b01, b02, b11, b12, b22, mu, out):
    """The unit null vector of B - mu I: the largest of the three cross products of its rows (Kopp 2008)."""
    r00 = b00 - mu; r11 = b11 - mu; r22 = b22 - mu
    # rows (r00, b01, b02), (b01, r11, b12), (b02, b12, r22)
    x0 = b01 * b12 - b02 * r11; y0 = b02 * b01 - r00 * b12; z0 = r00 * r11 - b01 * b01          # row0 x row1
    x1 = b01 * r22 - b02 * b12; y1 = b02 * b02 - r00 * r22; z1 = r00 * b12 - b01 * b02          # row0 x row2
    x2 = r11 * r22 - b12 * b12; y2 = b12 * b02 - b01 * r22; z2 = b01 * b12 - r11 * b02          # row1 x row2
    n0 = x0 * x0 + y0 * y0 + z0 * z0; n1 = x1 * x1 + y1 * y1 + z1 * z1; n2 = x2 * x2 + y2 * y2 + z2 * z2
    if n0 >= n1 and n0 >= n2:
        s = 1.0 / np.sqrt(n0); out[0] = x0 * s; out[1] = y0 * s; out[2] = z0 * s
    elif n1 >= n2:
        s = 1.0 / np.sqrt(n1); out[0] = x1 * s; out[1] = y1 * s; out[2] = z1 * s
    else:
        s = 1.0 / np.sqrt(n2); out[0] = x2 * s; out[1] = y2 * s; out[2] = z2 * s


@njit(cache=True, parallel=True)
def eigh3(A, vectors=True):
    """Eigenvalues (n, 3) ascending and eigenvectors (n, 3, 3) as columns of the symmetric A (n, 3, 3) (the upper triangle is read)."""
    n = A.shape[0]; w = np.empty((n, 3)); V = np.empty((n, 3, 3))       # V of a Jacobi tensor is written either way
    for i in prange(n):
        a00 = A[i, 0, 0]; a01 = A[i, 0, 1]; a02 = A[i, 0, 2]; a11 = A[i, 1, 1]; a12 = A[i, 1, 2]; a22 = A[i, 2, 2]
        m = (a00 + a11 + a22) / 3.0
        b00 = a00 - m; b11 = a11 - m; b22 = a22 - m
        p2 = (b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)) / 6.0
        p = np.sqrt(p2)
        r = 1.0
        if p > 0.0:
            ip = 1.0 / p
            c00 = b00 * ip; c11 = b11 * ip; c22 = b22 * ip; c01 = a01 * ip; c02 = a02 * ip; c12 = a12 * ip
            r = 0.5 * (c00 * (c11 * c22 - c12 * c12) - c01 * (c01 * c22 - c12 * c02) + c02 * (c01 * c12 - c11 * c02))
            r = min(max(r, -1.0), 1.0)
        if 1.0 - abs(r) < R_JACOBI:                # close or equal eigenvalues: Jacobi, then sorted
            _jacobi(a00, a01, a02, a11, a12, a22, w, V, i)
            for k in range(2):                     # insertion sort of three, columns along
                for j in range(2 - k):
                    if w[i, j] > w[i, j + 1]:
                        t = w[i, j]; w[i, j] = w[i, j + 1]; w[i, j + 1] = t
                        for q in range(3):
                            t = V[i, q, j]; V[i, q, j] = V[i, q, j + 1]; V[i, q, j + 1] = t
            continue
        phi = np.arccos(r) / 3.0
        mu1 = 2.0 * p * np.cos(phi)                # the largest shifted eigenvalue
        mu3 = 2.0 * p * np.cos(phi + _TWO_PI_3)    # the smallest
        mu2 = -mu1 - mu3                           # tr B = 0
        w[i, 0] = m + mu3; w[i, 1] = m + mu2; w[i, 2] = m + mu1
        if vectors:
            v1 = np.empty(3); v3 = np.empty(3)
            _vector(b00, a01, a02, b11, a12, b22, mu1, v1)
            _vector(b00, a01, a02, b11, a12, b22, mu3, v3)
            d = v3[0] * v1[0] + v3[1] * v1[1] + v3[2] * v1[2]          # one Gram-Schmidt step: v3 orthogonal to v1 to round-off
            v3[0] -= d * v1[0]; v3[1] -= d * v1[1]; v3[2] -= d * v1[2]
            s = 1.0 / np.sqrt(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2]); v3[0] *= s; v3[1] *= s; v3[2] *= s
            V[i, 0, 0] = v3[0]; V[i, 1, 0] = v3[1]; V[i, 2, 0] = v3[2]
            V[i, 0, 2] = v1[0]; V[i, 1, 2] = v1[1]; V[i, 2, 2] = v1[2]
            V[i, 0, 1] = v1[1] * v3[2] - v1[2] * v3[1]                  # v2 = v1 x v3
            V[i, 1, 1] = v1[2] * v3[0] - v1[0] * v3[2]
            V[i, 2, 1] = v1[0] * v3[1] - v1[1] * v3[0]
    return w, V


def eigh(A):
    """numpy.linalg.eigh for (..., 3, 3) symmetric tensors, closed form: (w ascending, V with the eigenvectors as columns)."""
    A = np.asarray(A, float); sh = A.shape[:-2]
    w, V = eigh3(np.ascontiguousarray(A.reshape(-1, 3, 3)), True)
    return w.reshape(sh + (3,)), V.reshape(sh + (3, 3))


def eigvalsh(A):
    """numpy.linalg.eigvalsh for (..., 3, 3) symmetric tensors, closed form, ascending."""
    A = np.asarray(A, float); sh = A.shape[:-2]
    w, _ = eigh3(np.ascontiguousarray(A.reshape(-1, 3, 3)), False)
    return w.reshape(sh + (3,))
