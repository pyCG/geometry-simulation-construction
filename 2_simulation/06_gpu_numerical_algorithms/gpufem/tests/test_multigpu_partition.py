"""H6 multi-GPU: the slab partition (host side, no GPU needed). The local rows times the extended vector
[left halo | own | right halo] must give the rows of the global SpMV."""
import numpy as np
import pytest

from gpufem import apply_dirichlet, box_mesh, face_traction, isotropic_elasticity, node_dofs, perturb_interior
from gpufem import core
from gpufem.multigpu import partition


@pytest.mark.parametrize("p", [1, 2, 3])
def test_partition_reproduces_global_spmv(tmp_path, p):
    nx, ny, nz = 3, 4, 6
    mesh = perturb_interior(box_mesh(1.0, 1.0, 2.0, nx, ny, nz), 0.2, seed=1)
    D = isotropic_elasticity(30e3, 0.2)
    f = face_traction(mesh, 2, 1, (0.0, 0.0, -1.0))
    K_ff, b, _, _ = apply_dirichlet(core.assemble(mesh, D), f, node_dofs(mesh.face_nodes(2, 0)))
    plane = 3 * (nx + 1) * (ny + 1)
    ranges = partition(K_ff, b, plane, p, tmp_path)
    x = np.random.default_rng(0).standard_normal(K_ff.shape[0])
    y = K_ff @ x
    assert ranges[0][0] == 0 and ranges[-1][1] == K_ff.shape[0]
    for r, (start, stop) in enumerate(ranges):
        d = np.load(tmp_path / f"rank{r}.npz")
        left, right = int(d["left"]), int(d["right"])
        ext = x[start - left:stop + right]
        n_own = stop - start
        y_local = np.zeros(n_own)
        for i in range(n_own):
            for k in range(d["indptr"][i], d["indptr"][i + 1]):
                y_local[i] += d["data"][k] * ext[d["indices"][k]]
        assert np.allclose(y_local, y[start:stop], rtol=1e-12, atol=1e-9 * np.abs(y).max())
        assert np.allclose(d["b"], b[start:stop])
