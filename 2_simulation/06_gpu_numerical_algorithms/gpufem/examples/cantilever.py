"""Cantilever under a tip shear load: mesh refinement against Timoshenko beam theory.

Full-integration Hex8 shear-locks in bending, so coarse meshes are too stiff and the tip
deflection converges from below. Run:  python examples/cantilever.py
Writes results/cantilever.vtk (open in ParaView).
"""
from pathlib import Path

import numpy as np

from gpufem import (assemble_stiffness, box_mesh, element_center_strains, face_traction,
                    isotropic_elasticity, node_dofs, solve, stresses, von_mises, write_vtk)

L, B, H = 10.0, 1.0, 1.0            # length, width, height
E, NU, P = 210e3, 0.3, 1.0          # tip force P in -z


def timoshenko_tip_deflection():
    I, A, G, kappa = B * H**3 / 12.0, B * H, E / (2.0 * (1.0 + NU)), 5.0 / 6.0
    return P * L**3 / (3.0 * E * I) + P * L / (kappa * G * A)


def tip_deflection(nx, ny, nz, vtk_path=None):
    mesh = box_mesh(L, B, H, nx, ny, nz)
    D = isotropic_elasticity(E, NU)
    K = assemble_stiffness(mesh, D)
    f = face_traction(mesh, axis=0, side=1, traction=(0.0, 0.0, -P / (B * H)))
    u, info = solve(K, f, node_dofs(mesh.face_nodes(0, 0)), 0.0, method="cg", tol=1e-10)
    tip = mesh.face_nodes(0, 1)
    if vtk_path:
        s = stresses(element_center_strains(mesh, u), D)
        write_vtk(vtk_path, mesh, point_data={"displacement": u.reshape(-1, 3)},
                  cell_data={"von_mises": von_mises(s), "sigma_xx": s[:, 0]})
    return -u[3 * tip + 2].mean(), mesh.n_dofs, info.iterations


if __name__ == "__main__":
    ref = timoshenko_tip_deflection()
    print(f"Timoshenko reference tip deflection: {ref:.6e}\n")
    print(f"{'mesh':>12} {'dofs':>8} {'CG its':>7} {'tip defl.':>12} {'ratio':>7}")
    levels = [(5, 1, 1), (10, 1, 1), (20, 2, 2), (40, 4, 4), (80, 8, 8)]
    for i, (nx, ny, nz) in enumerate(levels):
        out = Path(__file__).resolve().parents[1] / "results" / "cantilever.vtk" if i == len(levels) - 1 else None
        w, ndofs, its = tip_deflection(nx, ny, nz, out)
        print(f"{f'{nx}x{ny}x{nz}':>12} {ndofs:>8} {its:>7} {w:>12.6e} {w / ref:>7.4f}")
    print(f"\nVTK written to {out}")
