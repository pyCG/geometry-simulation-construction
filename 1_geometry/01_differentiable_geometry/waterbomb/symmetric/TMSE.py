"""
Thick Module with Slits Extended (TMSE) — extends TMS for full assembly compatibility.
"""
import numpy as np

from .. import dual as D


class TMSE:

    def thick_module_slits_extended(self):
        # Reference assembled module for extension
        self.X_aux_j = (
            self.rotate_points(self.X_ur_TMS * self.s_ll, self.R_x, self.e_x_y_vector * self.s_ll)
            + self.s_h_ij
            + 2 * self.e_x_y_vector
        )
        self.I_aux_j = self.I_ur_SURFACES_TMS.copy()

        # Define TMSE as a copy of TMS
        self.X_ur_TMSE = self.X_ur_TMS.copy()
        self.I_ur_SURFACES_TMSE = self.I_ur_SURFACES_TMS.copy()

        # Extension of the nodes
        self.X_ur_TMSE[23] = self.X_aux_j[3]
        self.X_ur_TMSE[11] = self.X_ur_TMSE[23] - self.h_vector

        self.X_ur_TMSE[14] = self.X_aux_j[4]
        self.X_ur_TMSE[2] = self.X_ur_TMSE[14] - self.h_vector

        self.X_ur_TMSE[24] = self.X_ur_TMSE[24] + (self.X_aux_j[5] - self.X_ur_TMSE[27])
        self.X_ur_TMSE[27] = self.X_aux_j[5]
        self.X_ur_TMSE[18][0] = self.X_ur_TMSE[23][0]
        self.X_ur_TMSE[22][0] = self.X_ur_TMSE[23][0]
        self.X_ur_TMSE[10][0] = self.X_ur_TMSE[23][0]
        self.X_ur_TMSE[6][0] = self.X_ur_TMSE[23][0]

        self.X_ur_TMSE[0] = [self.X_ur_TMSE[0][0], self.X_aux_j[18][1], self.X_aux_j[18][2]]
        self.X_ur_TMSE[12] = self.X_ur_TMSE[0] + self.h_vector

        self.X_ur_TMSE = np.vstack(
            [self.X_ur_TMSE, [self.X_ur_TMSE[1][0], self.X_aux_j[18][1], self.X_aux_j[18][2]]]
        )
        self.X_ur_TMSE = np.vstack(
            [self.X_ur_TMSE, [self.X_ur_TMSE[1][0], self.X_aux_j[18][1], self.X_aux_j[18][2] + self.h]]
        )
        self.X_ur_TMSE = np.vstack(
            [self.X_ur_TMSE, self.X_ur_TMSE[29] + (self.X_ur_TMSE[32] - self.X_ur_TMSE[13])]
        )

        # Adapt the connectivity for the TMSE module
        self.I_ur_SURFACES_TMSE[3] = [0, 3, 4, 1, 31]
        self.I_ur_SURFACES_TMSE[10] = [12, 15, 16, 13, 32]
        self.I_ur_SURFACES_TMSE[21] = [0, 12, 32, 31]
        self.I_ur_SURFACES_TMSE[27] = [31, 32, 33]
        self.I_ur_SURFACES_TMSE.append([33, 32, 13, 29])
        self.I_ur_SURFACES_TMSE.append([31, 33, 29, 1])

        # Create compatible surfaces for ATENA (from two extended assembled modules)
        self.X_ur_TMSE = np.vstack(
            [self.X_ur_TMSE,
             self.rotate_point(self.X_ur_TMSE[1] * self.s_ll, self.R_x, self.e_x_y_vector * self.s_ll)
             + self.s_h_ij + 2 * self.e_x_y_vector]
        )
        self.X_ur_TMSE = np.vstack(
            [self.X_ur_TMSE,
             self.rotate_point(self.X_ur_TMSE[29] * self.s_ll, self.R_x, self.e_x_y_vector * self.s_ll)
             + self.s_h_ij + 2 * self.e_x_y_vector]
        )
        self.X_ur_TMSE = np.vstack(
            [self.X_ur_TMSE,
             self.rotate_point(self.X_ur_TMSE[31] * self.s_ll, self.R_x, self.e_x_y_vector * self.s_ll)
             + self.s_h_ij + 2 * self.e_x_y_vector]
        )

        # compatibility at the mountain
        self.I_ur_SURFACES_TMSE[13] = [36, 18, 23, 14, 34]
        self.I_ur_SURFACES_TMSE[12] = [34, 14, 27, 28]
        self.I_ur_SURFACES_TMSE.append([17, 36, 34])
        self.I_ur_SURFACES_TMSE.append([34, 28, 30, 35])
        self.I_ur_SURFACES_TMSE.append([17, 34, 35, 30, 29, 13])

        # compatibility at the slit
        p1 = self.X_ur_TMSE[24]
        p2 = self.X_ur_TMSE[25]
        p3 = (
            self.rotate_point(self.X_ur_TMSE[5] * self.s_ll, self.R_x, self.e_x_y_vector * self.s_ll)
            + self.s_h_ij + 2 * self.e_x_y_vector
        )
        p4 = (
            self.rotate_point(self.X_ur_TMSE[2] * self.s_ll, self.R_x, self.e_x_y_vector * self.s_ll)
            + self.s_h_ij + 2 * self.e_x_y_vector
        )

        point = self.line_line_intersection(p1, p2, p3, p4)
        self.X_ur_TMSE = np.vstack([self.X_ur_TMSE, point[0]])
        self.I_ur_SURFACES_TMSE[24] = [37, 25, 28, 27]
        self.I_ur_SURFACES_TMSE.append([24, 37, 27])

        self.X_ur_TMSE = np.vstack(
            [self.X_ur_TMSE,
             self.rotate_point(point[0] * self.s_ll, self.R_x, self.e_x_y_vector * self.s_ll)
             + self.s_h_ij + 2 * self.e_x_y_vector]
        )
        self.I_ur_SURFACES_TMSE[5] = [2, 38, 25, 37, 24]
        self.I_ur_SURFACES_TMSE.append([25, 38, 5, 26])
        self.I_ur_SURFACES_TMSE[9] = [21, 22, 18, 36, 17]
        self.I_ur_SURFACES_TMSE[6] = [2, 38, 5, 6, 11]

    @staticmethod
    def line_line_intersection(p1, p2, p3, p4, eps=1e-10):
        """Find intersection point of two lines in 3D."""
        p1, p2, p3, p4 = map(D.asarr, (p1, p2, p3, p4))
        d1 = p2 - p1
        d2 = p4 - p3
        r = p1 - p3

        a = np.dot(d1, d1)
        b = np.dot(d1, d2)
        c = np.dot(d2, d2)
        d = np.dot(d1, r)
        e = np.dot(d2, r)

        denom = a * c - b * b
        if abs(denom) < eps:
            raise ValueError("Lines are parallel or degenerate.")

        t = (b * e - c * d) / denom
        s = (a * e - b * d) / denom

        closest1 = p1 + t * d1
        closest2 = p3 + s * d2
        distance = D.norm(closest1 - closest2)
        point = (closest1 + closest2) / 2.0

        return point, distance
