"""
Thick Module (TM) geometry — extrudes ZTM by thickness h.
"""
import numpy as np


class TM:

    def thick_module(self):
        self.X_ur_TM = np.vstack([self.X_ur_ZTM, self.X_ur_ZTM + self.h_vector])

        self.I_ur_SURFACES_TM = [
            # lower
            [7, 8, 4, 3],
            [8, 9, 5, 4],
            [9, 10, 6, 5],
            [3, 4, 1, 0],
            [4, 5, 1],
            [5, 2, 1],
            [5, 6, 11, 2],
            # upper
            [19, 20, 16, 15],
            [20, 21, 17, 16],
            [21, 22, 18, 17],
            [15, 16, 13, 12],
            [16, 17, 13],
            [17, 14, 13],
            [17, 18, 23, 14],
            # thickness sides
            [7, 8, 20, 19],
            [8, 9, 21, 20],
            [9, 10, 22, 21],
            [10, 6, 18, 22],
            [6, 11, 23, 18],
            [11, 2, 14, 23],
            [2, 1, 13, 14],
            [1, 0, 12, 13],
            [0, 3, 15, 12],
            [3, 7, 19, 15],
        ]
