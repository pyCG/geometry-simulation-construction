"""gpufem: a 3D Hex8 linear-elasticity solver, built step by step towards the GPU.

M1 = pure NumPy/SciPy reference implementation (the names exported below).
Later milestones live in submodules and leave M1 unchanged:
  gpufem.core        M2  C++ core (pybind11, optional; falls back to M1)
  gpufem.matrixfree  M4  matrix-free Q1/Q2 operator with sum factorisation
  gpufem.multigrid   M5  geometric multigrid preconditioner (float64 or float32)
  gpufem.krylov      PCG with any preconditioner, flexible PCG, pipelined PCG, s-step CG, Chebyshev iteration
  gpufem.gpu         M3  the operators, Krylov solvers and the multigrid V-cycle on an NVIDIA GPU (CuPy, optional)
  gpufem.multigpu    H6  distributed PCG / pipelined CG over the GPUs of one node (NCCL, optional)
"""
from .assembly import assemble_stiffness, face_traction
from .element import element_stiffness, element_volumes, isotropic_elasticity
from .io import write_vtk
from .mesh import HexMesh, box_mesh, element_dofs, node_dofs, perturb_interior
from .post import element_center_strains, stresses, von_mises
from .solver import SolveInfo, apply_dirichlet, pcg, solve

__version__ = "0.1.0"

__all__ = [
    "HexMesh", "box_mesh", "perturb_interior", "node_dofs", "element_dofs",
    "isotropic_elasticity", "element_stiffness", "element_volumes",
    "assemble_stiffness", "face_traction",
    "apply_dirichlet", "pcg", "solve", "SolveInfo",
    "element_center_strains", "stresses", "von_mises", "write_vtk",
]
