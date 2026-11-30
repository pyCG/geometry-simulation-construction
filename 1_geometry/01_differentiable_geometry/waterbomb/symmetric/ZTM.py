"""
Zero-Thickness Module (ZTM) geometry.
"""
import numpy as np


class ZTM:

    def zero_thickness_module(self):
        # Lower nodes without e_x and e_y shift
        self.C_ur = np.array([0, 0, 0])
        self.H_ur = np.array([0, self.y_folded, self.z_folded])
        self.U_ur = np.array([self.x_folded, self.y_folded, self.z_folded])
        self.V_ur = np.array([self.c * self.sg, 0, self.c * self.cg])
        self.W_ur = self.V_ur - self.R_x @ (self.U_ur * self.s_ll)
        self.M_ur = np.array([self.a + self.c * self.sg, 0, self.c * self.cg])

        # Add the shift e_x and e_y
        self.C_ur_i = self.C_ur + self.e_x_y_vector
        self.U_ur_i = self.U_ur + self.e_x_y_vector
        self.V_ur_i = self.V_ur + self.e_x_y_vector
        self.W_ur_i = self.W_ur + self.e_x_y_vector
        self.M_ur_i = self.M_ur + self.e_x_y_vector + self.e_x_vector
        self.H_mu_i = self.H_ur + self.e_y_vector
        self.O_center_i = np.array([0, 0, 0])
        self.C_mr_i = self.C_ur + self.e_x_vector
        self.V_mr_i = self.V_ur + self.e_x_vector
        self.M_mr_i = self.M_ur + 2 * self.e_x_vector
        self.C_mu_i = self.O_center_i + self.e_y_vector
        self.Q_ur_i = self.W_ur_i + self.e_x_vector

        self.X_ur_ZTM = np.array(
            [
                self.H_mu_i,      # 0
                self.U_ur_i,      # 1
                self.W_ur_i,      # 2
                self.C_mu_i,      # 3
                self.C_ur_i,      # 4
                self.V_ur_i,      # 5
                self.M_ur_i,      # 6
                self.O_center_i,  # 7
                self.C_mr_i,      # 8
                self.V_mr_i,      # 9
                self.M_mr_i,      # 10
                self.Q_ur_i,      # 11
            ]
        )

        # Each entry is an ordered polygon of node indices
        self.I_ur_SURFACES_ZTM = [
            [7, 8, 4, 3],
            [8, 9, 5, 4],
            [9, 10, 6, 5],
            [3, 4, 1, 0],
            [4, 5, 1],
            [5, 2, 1],
            [5, 6, 11, 2],
        ]
