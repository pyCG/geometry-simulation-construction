"""
Rigid-body rotation and translation helpers for module assembly.
"""
import numpy as np

from .. import dual as D


class Assembly:

    @staticmethod
    def rotate_point(x, R, p):
        return R @ (x - p) + p

    @staticmethod
    def rotate_points(X, R, p):
        return (X - p) @ R.T + p

    def compute_translation_vector(self):
        """Compute translation vector t and least-squares coefficients."""
        W_ur_hi = self.W_ur + self.h_vector
        V_ur_hi = self.V_ur + self.h_vector
        C_ur_i = self.C_ur
        U_ur_i = self.U_ur
        U_ll_j = self.U_ur * self.s_ll
        W_ll_hj = W_ur_hi * self.s_ll

        d1 = W_ur_hi - V_ur_hi
        d2 = U_ur_i - C_ur_i

        q1 = U_ll_j @ self.R_x.T
        q2 = W_ll_hj @ self.R_x.T
        p1 = V_ur_hi
        p2 = C_ur_i

        r = (q1 - q2) - (p1 - p2)
        d1 = D.asarr(d1)
        d2 = D.asarr(d2)
        r = D.asarr(r)

        A = np.column_stack((d1, -d2))
        if A.dtype == object:
            # Dual parameters (waterbomb.dual): the 3x2 least squares by its normal equations (A^T A) x = A^T r
            g11, g12, g22 = A[:, 0] @ A[:, 0], A[:, 0] @ A[:, 1], A[:, 1] @ A[:, 1]
            b1, b2 = A[:, 0] @ r, A[:, 1] @ r
            det = g11 * g22 - g12 * g12
            x = ((g22 * b1 - g12 * b2) / det, (g11 * b2 - g12 * b1) / det)
        else:
            x, _, _, _ = np.linalg.lstsq(A, r, rcond=None)
        self.lambda_1, self.lambda_2 = x
        self.s_h_ij = p1 + self.lambda_2 * d1 - q1
