"""The M7 kernel on a CUDA device (warp_kernels.m7_core with FE_WARP_DEVICE=cuda) against Numba (fe_kernels.m7_core_numba, the
reference), on the random cracked states of outputs/gpu/bench_warp.py. Skipped without a CUDA device.

Diagnosis (23 Nov 2026, B200, Warp 1.19): every output agrees to rounding except zeta (and rN at single points) where the normal
stiffness of the planes has decayed: fz = 1 / (1 + (40 zeta0)^2 + (40 zeta0)^4) makes ENd and with it bulk = sum(ENd W) / 3 vanish, and
dz = |dV - (sv - s0v) / max(bulk, 1e-30)| divides a difference of two equal sums, rounding noise, by that vanishing stiffness. Warp
compiles CUDA with --fmad=true (fused multiply-add, hard-coded in Warp 1.19), so sv carries other rounding than in Numba and the noise
differs by orders of magnitude. Not an indexing bug. The Numba value at those points is noise as well; making the increment
well-conditioned is a change of the law (all M7 results), left to the user. FE_KERNELS=warp with FE_WARP_DEVICE=cuda stays off.

The test pins this: on the points with fz above 1e-8 every output agrees to 1e-9 of its scale; every disagreeing point lies where fz is
below that."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

wp = pytest.importorskip("warp")
wp.init()
if wp.get_cuda_device_count() < 1:
    pytest.skip("no CUDA device", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outputs" / "gpu"))
from bench_warp import m7_args                     # noqa: E402

from fesolver import fe_kernels as fk              # noqa: E402
from fesolver import warp_kernels as wk            # noqa: E402

NAMES = ("sig", "sN", "sL", "sM", "eN_pos", "eN_neg", "sV", "zeta", "rN", "rT")


def test_m7_cuda_equals_numba_where_the_planes_keep_stiffness(monkeypatch):
    n = 20000
    args = m7_args(n)
    a = fk.m7_core_numba(*args)
    monkeypatch.setenv("FE_WARP_DEVICE", "cuda:0"); monkeypatch.setattr(wk, "_DEVICE", None)
    b = wk.m7_core(*args)
    z40 = 40.0 * args[8]
    fz = 1.0 / (1.0 + z40 ** 2 + z40 ** 4)
    stiff = fz > 1e-8
    assert stiff.sum() > n // 4
    for name, x, y in zip(NAMES, a, b):
        x = np.asarray(x); y = np.asarray(y)
        d = np.abs(x - y).reshape(n, -1).max(axis=1) / (np.abs(x[stiff]).max() + 1e-300)
        assert d[stiff].max() < 1e-9, name                         # where the law is well-conditioned: rounding only
        assert np.all(~stiff[d > 1e-9]), name                     # every disagreement where the normal stiffness has vanished
