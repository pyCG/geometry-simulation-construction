"""
Semi-symmetric waterbomb module geometry.

Generated from PhD/02_SemiSymmetric_Waterbomb/notebooks/S01_Module_Construction.ipynb
(the derivation notebook) by stripping display-only lines -- the same
transformation S03's former in-notebook loader applied. Regenerate after
changing S01, or edit here and back-port.

Importing this module BUILDS the reference geometry (a few seconds).
"""


import numpy as np
import k3d

np.set_printoptions(precision=6, suppress=True)

# Half-turn rotation used to recover the opposite quarters.
R_z_pi = np.array([
    [-1.0,  0.0, 0.0],
    [ 0.0, -1.0, 0.0],
    [ 0.0,  0.0, 1.0],
], dtype=float)


# Rotate one 3D point by pi around the global z-axis.
def rotate_z_pi(point):
    return R_z_pi @ np.asarray(point, dtype=float)


# Rotate a complete node array by pi around the global z-axis.
def rotate_nodes_z_pi(nodes):
    nodes = np.asarray(nodes, dtype=float)
    return (R_z_pi @ nodes.T).T


def unit_vector(vector, eps=1e-12):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm < eps:
        raise ValueError("cannot normalize a near-zero vector")
    return vector / norm


def point_to_plane_distance(point, plane_points):
    plane_points = np.asarray(plane_points, dtype=float)
    point = np.asarray(point, dtype=float)
    normal = np.cross(plane_points[1] - plane_points[0], plane_points[2] - plane_points[0])
    normal = unit_vector(normal)
    return abs(np.dot(point - plane_points[0], normal))


# Convert triangular faces into unique graph edges for line plotting.
def unique_segments_from_faces(faces):
    segments = set()
    for face in np.asarray(faces, dtype=int):
        for i, j in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])]:
            segments.add(tuple(sorted((int(i), int(j)))))
    return np.array(sorted(segments), dtype=np.uint32)


# Convert polygon boundary loops into unique graph edges without adding triangulation diagonals.
def unique_segments_from_polygons(polygons):
    segments = set()
    for polygon in polygons:
        n = len(polygon)
        for i in range(n):
            a = int(polygon[i])
            b = int(polygon[(i + 1) % n])
            segments.add(tuple(sorted((a, b))))
    return np.array(sorted(segments), dtype=np.uint32)


# Numerical reference cell with the reduced node set used for the module construction.
class SemiSymmetricWaterbombKinematics:

    def __init__(self, a_num=1.0, b_num=2.0, c_num=1.0, e_x_num=0.12, e_y_num=0.08, gamma_num=0.8, delta_beta_num=0.04, h_num=0.08):
        self.a_num = a_num
        self.b_num = b_num
        self.c_num = c_num
        self.e_x_num = e_x_num
        self.e_y_num = e_y_num
        self.gamma_num = gamma_num
        self.delta_beta_num = delta_beta_num
        self.h_num = h_num

        self._compute_angles()
        self._compute_nodes()
        self._build_connectivity()

    # Evaluate the semi-symmetric angle relations.
    def _compute_angles(self):
        a = self.a_num
        b = self.b_num
        gamma = self.gamma_num

        self.ab_sq_num = a**2 + b**2
        self.sin_g_num = np.sin(gamma)
        self.cos_g_num = np.cos(gamma)
        self.sin_2g_num = np.sin(2 * gamma)
        self.cos_2g_num = np.cos(2 * gamma)

        self.beta_sym_num = np.arccos((a * (1 - 2 * self.sin_g_num)) / np.sqrt(self.ab_sq_num))
        self.beta_num = self.beta_sym_num + self.delta_beta_num
        self.sin_b_num = np.sin(self.beta_num)
        self.cos_b_num = np.cos(self.beta_num)

        self.cos_psi1_num = ((b**2 - a**2) - a * np.sqrt(self.ab_sq_num) * self.cos_b_num) / (
            b * np.sqrt(self.ab_sq_num) * self.sin_b_num
        )
        self.cos_psi5_num = (np.sqrt(self.ab_sq_num) * self.cos_b_num - a * self.cos_2g_num) / (
            b * self.sin_2g_num
        )
        self.cos_psi6_num = (a - np.sqrt(self.ab_sq_num) * self.cos_b_num * self.cos_2g_num) / (
            np.sqrt(self.ab_sq_num) * self.sin_b_num * self.sin_2g_num
        )

        self.sin_psi1_num = np.sqrt(
            a**2 * (3 * b**2 - a**2)
            + 2 * a * (b**2 - a**2) * np.sqrt(self.ab_sq_num) * self.cos_b_num
            - self.ab_sq_num**2 * self.cos_b_num**2
        ) / (b * np.sqrt(self.ab_sq_num) * self.sin_b_num)
        self.sin_psi5_num = np.sqrt(
            b**2
            + 2 * a * np.sqrt(self.ab_sq_num) * self.cos_b_num * self.cos_2g_num
            - self.ab_sq_num * (self.cos_b_num**2 + self.cos_2g_num**2)
        ) / (b * self.sin_2g_num)
        self.sin_psi6_num = np.sqrt(
            b**2
            + 2 * a * np.sqrt(self.ab_sq_num) * self.cos_b_num * self.cos_2g_num
            - self.ab_sq_num * (self.cos_b_num**2 + self.cos_2g_num**2)
        ) / (np.sqrt(self.ab_sq_num) * self.sin_b_num * self.sin_2g_num)

        self.cos_phi1_num = self.cos_psi1_num * self.cos_psi6_num - self.sin_psi1_num * self.sin_psi6_num
        self.sin_phi1_num = self.sin_psi1_num * self.cos_psi6_num + self.cos_psi1_num * self.sin_psi6_num
        self.cos_phi2_num = self.cos_psi5_num
        self.sin_phi2_num = self.sin_psi5_num
        self.cos_phi3_num = self.cos_phi2_num
        self.sin_phi3_num = self.sin_phi2_num
        self.cos_phi4_num = self.cos_phi1_num
        self.sin_phi4_num = self.sin_phi1_num

    # Compute the reduced external-facet quarter nodes with local offsets.
    def _compute_nodes(self):
        a = self.a_num
        b = self.b_num
        c = self.c_num
        e_x = self.e_x_num
        e_y = self.e_y_num

        self.O_num = np.array([0.0, 0.0, 0.0], dtype=float)

        # Unoffset semi-symmetric vertices from the cell kinematics.
        V_ur_base = np.array([c * self.sin_g_num, 0.0, c * self.cos_g_num], dtype=float)
        V_ul_base = np.array([-c * self.sin_g_num, 0.0, c * self.cos_g_num], dtype=float)
        V_lr_base = rotate_z_pi(V_ul_base)
        V_ll_base = rotate_z_pi(V_ur_base)

        U_ur_base = np.array([
            a * self.sin_g_num - b * self.cos_phi1_num * self.cos_g_num,
            b * self.sin_phi1_num,
            a * self.cos_g_num + b * self.cos_phi1_num * self.sin_g_num,
        ], dtype=float)
        U_ul_base = np.array([
            -a * self.sin_g_num + b * self.cos_phi2_num * self.cos_g_num,
            b * self.sin_phi2_num,
            a * self.cos_g_num + b * self.cos_phi2_num * self.sin_g_num,
        ], dtype=float)
        U_lr_base = rotate_z_pi(U_ul_base)
        U_ll_base = rotate_z_pi(U_ur_base)

        # Local offset frame.
        # The local x-direction follows the inclined upper edge U_ul -> U_ur.
        # The local y-direction is the orthogonalized global upper-lower direction.
        self.local_x_direction_num = unit_vector(U_ur_base - U_ul_base)
        y_preference = np.array([0.0, 1.0, 0.0], dtype=float)
        y_candidate = y_preference - np.dot(y_preference, self.local_x_direction_num) * self.local_x_direction_num
        self.local_y_direction_num = unit_vector(y_candidate)

        # lambda_y keeps e_y as the intended upper-lower half-separation.
        local_x_z = self.local_x_direction_num[2]
        local_y_xy_norm = np.linalg.norm(self.local_y_direction_num[:2])
        minimum_e_y = abs(e_x * local_x_z)
        if e_y < minimum_e_y - 1e-12:
            raise ValueError("e_y is too small for the selected e_x and folded local x-direction.")
        self.local_y_center_length_num = (
            np.sqrt(max(e_y**2 - (e_x * local_x_z)**2, 0.0))
            / local_y_xy_norm
        )

        upper_center_offset = self.local_y_center_length_num * self.local_y_direction_num
        offset_ur = upper_center_offset + e_x * self.local_x_direction_num
        offset_ul = upper_center_offset - e_x * self.local_x_direction_num

        # C nodes of the separated central region.
        self.C_center_u_num = upper_center_offset
        self.C_center_l_num = rotate_z_pi(self.C_center_u_num)
        self.C_ur_num = offset_ur
        self.C_ul_num = offset_ul
        self.C_ll_num = rotate_z_pi(self.C_ur_num)
        self.C_lr_num = rotate_z_pi(self.C_ul_num)

        # V nodes follow the same local upper offsets. Lower V nodes are half-turn copies.
        self.V_ur_num = V_ur_base + offset_ur
        self.V_ul_num = V_ul_base + offset_ul
        self.V_ll_num = rotate_z_pi(self.V_ur_num)
        self.V_lr_num = rotate_z_pi(self.V_ul_num)

        # Outer vertices from the semi-symmetric angle relations plus the local upper offsets.
        # Lower outer vertices are half-turn copies of the upper outer vertices.
        self.U_ur_num = U_ur_base + offset_ur
        self.U_ul_num = U_ul_base + offset_ul
        self.U_ll_num = rotate_z_pi(self.U_ur_num)
        self.U_lr_num = rotate_z_pi(self.U_ul_num)
        self.U_center_u_num = 0.5 * (self.U_ur_num + self.U_ul_num)
        self.U_center_l_num = rotate_z_pi(self.U_center_u_num)

        # Global node order used by the reduced cell array crease_nodes_num.
        self.node_names = [
            "O",
            "C_center_u", "C_center_l",
            "C_ur", "C_ul", "C_ll", "C_lr",
            "V_ur", "V_ul", "V_ll", "V_lr",
            "U_ur", "U_ul", "U_lr", "U_ll", "U_center_u", "U_center_l",
        ]
        self.crease_nodes_num = np.array([
            self.O_num,
            self.C_center_u_num,
            self.C_center_l_num,
            self.C_ur_num,
            self.C_ul_num,
            self.C_ll_num,
            self.C_lr_num,
            self.V_ur_num,
            self.V_ul_num,
            self.V_ll_num,
            self.V_lr_num,
            self.U_ur_num,
            self.U_ul_num,
            self.U_lr_num,
            self.U_ll_num,
            self.U_center_u_num,
            self.U_center_l_num,
        ], dtype=float)

        # Local quarter arrays follow the order C, C_perp, U_perp, U, V.
        self.quarters = {
            "ur": self.crease_nodes_num[[3, 1, 15, 11, 7]],
            "ll": self.crease_nodes_num[[5, 2, 16, 14, 9]],
            "ul": self.crease_nodes_num[[4, 1, 15, 12, 8]],
            "lr": self.crease_nodes_num[[6, 2, 16, 13, 10]],
        }
        
        # Same quarter information stored as global indices for connectivity assembly.
        self.quarter_node_indices = {
            "ur": np.array([3, 1, 15, 11, 7], dtype=np.uint32),
            "ll": np.array([5, 2, 16, 14, 9], dtype=np.uint32),
            "ul": np.array([4, 1, 15, 12, 8], dtype=np.uint32),
            "lr": np.array([6, 2, 16, 13, 10], dtype=np.uint32),
        }

    def _build_connectivity(self):
        
        # Reduced external-facet topology. Local order: C, C_perp, U_perp, U, V.
        self.local_quarter_polygons = [
            [0, 3, 2, 1],
            [0, 4, 3],
        ]
        self.local_quarter_segment_connectivity = unique_segments_from_polygons(self.local_quarter_polygons)

        # Triangular mesh used only for K3D surface rendering.
        self.local_quarter_faces = np.array([
            [0, 3, 2], [0, 2, 1],
            [0, 4, 3],
        ], dtype=np.uint32)
        
        # Build the full cell face array by applying the local faces to all quarters.
        self.facet_connectivity = np.vstack([
            self.quarter_node_indices[quarter_name][self.local_quarter_faces]
            for quarter_name in ["ur", "ll", "ul", "lr"]
        ]).astype(np.uint32)

        # Build the visible fold-line graph from polygon boundaries, not from triangle diagonals.
        segment_set = set()
        for quarter_name in ["ur", "ll", "ul", "lr"]:
            indices = self.quarter_node_indices[quarter_name]
            for local_i, local_j in self.local_quarter_segment_connectivity:
                edge = tuple(sorted((int(indices[local_i]), int(indices[local_j]))))
                segment_set.add(edge)
        self.segment_connectivity = np.array(sorted(segment_set), dtype=np.uint32)

# Create one reference cell instance for the notebook.
wb = SemiSymmetricWaterbombKinematics(
    a_num=2.0,
    b_num=4.0,
    c_num=2.0,
    e_x_num=0.50,
    e_y_num=0.40,
    gamma_num=0.8,
    delta_beta_num=0.04,
    h_num=0.35,
)

def plot_quarters(wb):
    quarter_colors = {
        "ur": 0xE85D5D,
        "ll": 0xE85D5D,
        "ul": 0x4F8FD9,
        "lr": 0x4F8FD9,
    }
    local_faces = wb.local_quarter_faces

    plot = k3d.plot()

    for quarter_name in ["ur", "ll", "ul", "lr"]:
        nodes = wb.quarters[quarter_name].astype(np.float32)
        plot += k3d.mesh(
            nodes,
            local_faces,
            color=quarter_colors[quarter_name],
            side="double",
        )

    return plot


plot = plot_quarters(wb)


# Build an orthonormal local frame from three non-collinear points.
def reference_system_from_three_points(P0, P1, P2):
    P0 = np.asarray(P0, dtype=float)
    P1 = np.asarray(P1, dtype=float)
    P2 = np.asarray(P2, dtype=float)

    e1 = P1 - P0
    e1 = e1 / np.linalg.norm(e1)

    v2 = P2 - P0
    e2 = v2 - np.dot(v2, e1) * e1
    e2 = e2 / np.linalg.norm(e2)

    e3 = np.cross(e1, e2)
    e3 = e3 / np.linalg.norm(e3)

    return np.column_stack([e1, e2, e3])


# A rigid transform is determined by matching two local frames.
def rigid_transform_from_three_points(reference_points, target_points):
    reference_points = np.asarray(reference_points, dtype=float)
    target_points = np.asarray(target_points, dtype=float)

    reference_frame = reference_system_from_three_points(reference_points[0], reference_points[1], reference_points[2])
    target_frame = reference_system_from_three_points(target_points[0], target_points[1], target_points[2])

    R = target_frame @ reference_frame.T
    T = target_points[0] - R @ reference_points[0]

    return R, T


def transform_nodes(nodes, R, T):
    nodes = np.asarray(nodes, dtype=float)
    return (R @ nodes.T).T + T


# Compatibility anchors without local offsets; P and Q remain closed-form cell centers.
def compute_compatibility_anchor_nodes(wb):
    a = wb.a_num
    b = wb.b_num
    c = wb.c_num

    O = np.array([0.0, 0.0, 0.0], dtype=float)
    V_r = np.array([ c * wb.sin_g_num, 0.0, c * wb.cos_g_num], dtype=float)
    V_l = rotate_z_pi(V_r)

    U_ur = np.array([
        a * wb.sin_g_num - b * wb.cos_phi1_num * wb.cos_g_num,
        b * wb.sin_phi1_num,
        a * wb.cos_g_num + b * wb.cos_phi1_num * wb.sin_g_num,
    ], dtype=float)
    U_ul = np.array([
        -a * wb.sin_g_num + b * wb.cos_phi2_num * wb.cos_g_num,
        b * wb.sin_phi2_num,
        a * wb.cos_g_num + b * wb.cos_phi2_num * wb.sin_g_num,
    ], dtype=float)

    return {
        "O": O,
        "V_l": V_l,
        "V_r": V_r,
        "U_ur": U_ur,
        "U_ul": U_ul,
        "U_lr": rotate_z_pi(U_ul),
        "U_ll": rotate_z_pi(U_ur),
    }


# Compute P and Q centers and their rigid transforms relative to O.
def compute_neighbor_centers_and_transforms(wb, swap_tu=True):
    a = wb.a_num
    b = wb.b_num
    c = wb.c_num
    anchors = compute_compatibility_anchor_nodes(wb)

    cos_phi1_phi3 = wb.cos_phi1_num * wb.cos_phi3_num - wb.sin_phi1_num * wb.sin_phi3_num
    sin_phi1_phi3 = wb.sin_phi1_num * wb.cos_phi3_num + wb.cos_phi1_num * wb.sin_phi3_num

    D = (a - c)**2 + b**2
    d = np.sqrt(D)
    E = (a - c)**2 + b**2 * cos_phi1_phi3
    W = 2 * (1 - cos_phi1_phi3) * (
        (a**2 - wb.cos_phi2_num * wb.cos_phi4_num * b**2) * c**2 * wb.sin_2g_num**2
        - a * b * c * (wb.cos_phi2_num + wb.cos_phi4_num) * (2 * a + c * (wb.cos_2g_num - 1)) * wb.sin_2g_num
        - 2 * a**2 * c * (2 * a - c) * (wb.cos_2g_num + 1)
        + 2 * a**2 * b**2 * (cos_phi1_phi3 + 1)
    ) - D * (wb.cos_phi2_num - wb.cos_phi4_num)**2 * c**2 * wb.sin_2g_num**2

    S_rho = 4 * a * b**2 * (b * wb.cos_phi2_num * wb.sin_2g_num + a * (wb.cos_2g_num + 1)) - wb.ab_sq_num * (b * wb.cos_phi2_num * wb.sin_2g_num + a * (wb.cos_2g_num + 1))**2
    T_rho = (cos_phi1_phi3 - 1) * (
        a * (b**2 * (cos_phi1_phi3 + 1) + 2 * a * (a - c)) * (wb.cos_2g_num + 1)
        + b * ((D + E) * wb.cos_phi2_num + (a - c) * c * (wb.cos_phi2_num + wb.cos_phi4_num)) * wb.sin_2g_num
        - 2 * a * b**2 * (cos_phi1_phi3 + 1)
    )
    S_sigma = 4 * a * b**2 * (b * wb.cos_phi4_num * wb.sin_2g_num + a * (wb.cos_2g_num + 1)) - wb.ab_sq_num * (b * wb.cos_phi4_num * wb.sin_2g_num + a * (wb.cos_2g_num + 1))**2
    T_sigma = (cos_phi1_phi3 - 1) * (
        a * (b**2 * (cos_phi1_phi3 + 1) + 2 * a * (a - c)) * (wb.cos_2g_num + 1)
        + b * ((D + E) * wb.cos_phi4_num + (a - c) * c * (wb.cos_phi2_num + wb.cos_phi4_num)) * wb.sin_2g_num
        - 2 * a * b**2 * (cos_phi1_phi3 + 1)
    )

    t_paper = (
        -b * (a - c) * (cos_phi1_phi3 - 1) * np.sqrt(W)
        - b * (c * (wb.cos_phi4_num * E - wb.cos_phi2_num * D) * sin_phi1_phi3 * wb.sin_2g_num + a * b * sin_phi1_phi3 * (cos_phi1_phi3 - 1) * (2 * a + c * (wb.cos_2g_num - 1)))
        - (cos_phi1_phi3 - 1) * (D + E) * np.sqrt(S_sigma)
    ) / (d * (-b * sin_phi1_phi3 * np.sqrt(W) - T_sigma))
    u_paper = (
        -b * (a - c) * (cos_phi1_phi3 - 1) * np.sqrt(W)
        - b * (c * (wb.cos_phi2_num * E - wb.cos_phi4_num * D) * sin_phi1_phi3 * wb.sin_2g_num + a * b * sin_phi1_phi3 * (cos_phi1_phi3 - 1) * (2 * a + c * (wb.cos_2g_num - 1)))
        - (cos_phi1_phi3 - 1) * (D + E) * np.sqrt(S_rho)
    ) / (d * (-b * sin_phi1_phi3 * np.sqrt(W) - T_rho))

    # Use the corrected branch convention for the P and Q assignments.
    if swap_tu:
        t = u_paper
        u = t_paper
    else:
        t = t_paper
        u = u_paper

    scalar_P = 1 / (d**2 * (1 + t**2))
    P = np.array([
        scalar_P * (2 * b * c * d * wb.cos_g_num * wb.sin_phi1_num * t + ((a + c) * wb.sin_g_num - b * wb.cos_g_num * wb.cos_phi1_num) * d**2 * t**2 + (a**2 + b**2 - c**2) * ((a - c) * wb.sin_g_num - b * wb.cos_g_num * wb.cos_phi1_num)),
        scalar_P * (2 * b * c * d * wb.cos_phi1_num * t + (d**2 * t**2 + a**2 + b**2 - c**2) * b * wb.sin_phi1_num),
        scalar_P * (-2 * b * c * d * wb.sin_g_num * wb.sin_phi1_num * t + ((a + c) * wb.cos_g_num + b * wb.sin_g_num * wb.cos_phi1_num) * d**2 * t**2 + (a**2 + b**2 - c**2) * ((a - c) * wb.cos_g_num + b * wb.sin_g_num * wb.cos_phi1_num)),
    ], dtype=float)

    scalar_Q = 1 / (d**2 * (1 + u**2))
    Q = np.array([
        scalar_Q * (2 * b * c * d * wb.cos_g_num * wb.sin_phi3_num * u + ((a + c) * wb.sin_g_num - b * wb.cos_g_num * wb.cos_phi3_num) * d**2 * u**2 + (a**2 + b**2 - c**2) * ((a - c) * wb.sin_g_num - b * wb.cos_g_num * wb.cos_phi3_num)),
        scalar_Q * (-2 * b * c * d * wb.cos_phi3_num * u - (d**2 * u**2 + a**2 + b**2 - c**2) * b * wb.sin_phi3_num),
        scalar_Q * (-2 * b * c * d * wb.sin_g_num * wb.sin_phi3_num * u + ((a + c) * wb.cos_g_num + b * wb.sin_g_num * wb.cos_phi3_num) * d**2 * u**2 + (a**2 + b**2 - c**2) * ((a - c) * wb.cos_g_num + b * wb.sin_g_num * wb.cos_phi3_num)),
    ], dtype=float)

    P_base = P.copy()
    Q_base = Q.copy()

    # P and Q remain the closed-form neighboring cell centers.
    # The local offsets are carried by the cell nodes, not by shifting the P and Q centers.

    # Place cell P by matching three compatible anchor-node correspondences.
    R_OP, T_OP = rigid_transform_from_three_points(
        np.array([anchors["O"], anchors["V_l"], anchors["U_ll"]], dtype=float),
        np.array([P, anchors["U_ur"], anchors["V_r"]], dtype=float),
    )
    # Place cell Q by matching three compatible anchor-node correspondences.
    R_OQ, T_OQ = rigid_transform_from_three_points(
        np.array([anchors["O"], anchors["U_ul"], anchors["V_l"]], dtype=float),
        np.array([Q, anchors["V_r"], anchors["U_lr"]], dtype=float),
    )

    return {
        "P": P,
        "Q": Q,
        "P_base": P_base,
        "Q_base": Q_base,
        "anchors": anchors,
        "transform_OP": {"R": R_OP, "T": T_OP},
        "transform_OQ": {"R": R_OQ, "T": T_OQ},
        "t": t,
        "u": u,
    }


# Merge coincident nodes after stacking quarter pieces.
def merge_duplicate_nodes(nodes, faces, tolerance=1e-9, return_mapping=False):
    unique_nodes = []
    old_to_new = []

    for node in np.asarray(nodes, dtype=float):
        match_index = None
        for unique_index, unique_node in enumerate(unique_nodes):
            if np.linalg.norm(node - unique_node) < tolerance:
                match_index = unique_index
                break

        if match_index is None:
            match_index = len(unique_nodes)
            unique_nodes.append(node)

        old_to_new.append(match_index)

    old_to_new = np.array(old_to_new, dtype=np.uint32)
    merged_faces = old_to_new[np.asarray(faces, dtype=np.uint32)]

    if return_mapping:
        return np.array(unique_nodes, dtype=float), merged_faces.astype(np.uint32), old_to_new
    return np.array(unique_nodes, dtype=float), merged_faces.astype(np.uint32)


def deduplicate_segments(segments):
    segment_set = set()
    for i, j in np.asarray(segments, dtype=np.uint32):
        if int(i) != int(j):
            segment_set.add(tuple(sorted((int(i), int(j)))))
    return np.array(sorted(segment_set), dtype=np.uint32)


def remap_local_indices(local_items, index_map):
    return np.array([
        [index_map[int(index)] for index in item]
        for item in local_items
    ], dtype=np.uint32)


# Explicit reduced module-part notation used in all later connectivity arrays.
module_quarter_node_names = [
    "C",                  # 0
    "C_mid",              # 1
    "U_mid",              # 2
    "U",                  # 3
    "V",                  # 4
    "neighbor_C",     # 5
    "neighbor_C_mid",     # 6
    "neighbor_U_mid",     # 7
]
module_quarter_node_index = {name: index for index, name in enumerate(module_quarter_node_names)}

# Before merging, the two reduced quarters are stacked as
# [C, C_mid, U_mid, U, V, neighbor_C, neighbor_C_mid,
#  neighbor_U_mid, neighbor_U, neighbor_V].
# The following visible map is the complete contact rule:
# neighbor_V -> U and neighbor_U -> V.
stacked_to_module_quarter_connectivity = np.array([
    0, 1, 2, 3, 4,
    5, 6, 7, 4, 3,
], dtype=np.uint32)
module_quarter_representative_stack_indices = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint32)


# Build one module quarter from two reduced external-facet quarters.
def build_module_quarter_from_quarters(central_quarter, neighbor_quarter, local_faces, local_segments):
    # Local order for both pieces: C, C_mid, U_mid, U, V.
    central_nodes = np.asarray(central_quarter, dtype=float)
    neighbor_nodes = np.asarray(neighbor_quarter, dtype=float)
    central_faces = np.asarray(local_faces, dtype=np.uint32)
    central_segments = np.asarray(local_segments, dtype=np.uint32)

    # Stacked local indices:
    # 0..4 = central reduced quarter.
    # 5    = neighbor C.
    # 6    = neighbor C_mid.
    # 7    = neighbor U_mid.
    # 8    = neighbor U, which is the same contact point as central V.
    # 9    = neighbor V, which is the same contact point as central U.
    stacked_nodes = np.vstack([central_nodes, neighbor_nodes])

    # Only the two physical contact nodes are merged.
    # Final order: C, C_mid, U_mid, U, V, neighbor C, neighbor C_mid, neighbor U_mid.
    old_to_new = stacked_to_module_quarter_connectivity.copy()

    nodes = np.asarray(stacked_nodes[module_quarter_representative_stack_indices], dtype=float)

    neighbor_index_map = {
        0: 5,
        1: 6,
        2: 7,
        3: 8,
        4: 9,
    }

    neighbor_faces = remap_local_indices(local_faces, neighbor_index_map)
    neighbor_segments = remap_local_indices(local_segments, neighbor_index_map)

    stacked_faces = np.vstack([central_faces, neighbor_faces])
    stacked_segments = np.vstack([central_segments, neighbor_segments])

    faces = old_to_new[stacked_faces].astype(np.uint32)
    segments = deduplicate_segments(old_to_new[stacked_segments])

    return {
        "nodes": nodes,
        "faces": faces,
        "segments": segments,
    }

def rotate_module_quarter_z_pi(module_quarter):
    return {
        "nodes": rotate_nodes_z_pi(module_quarter["nodes"]),
        "faces": module_quarter["faces"].copy(),
        "segments": module_quarter["segments"].copy(),
    }


# Place an appended reduced quarter using the module contact edge as the primary constraint.
def contact_edge_quarter_transform(moving_quarter, target_quarter, neighbor_displacement):
    # Local order: C, C_mid, U_mid, U, V.
    shifted_c_target = target_quarter[0] + neighbor_displacement

    R, T = rigid_transform_from_three_points(
        np.array([moving_quarter[4], moving_quarter[3], moving_quarter[0]], dtype=float),
        np.array([target_quarter[3], target_quarter[4], shifted_c_target], dtype=float),
    )

    return R, T, shifted_c_target

# Compute the two independent right-side module quarters.
def compute_independent_right_module_quarters(wb):
    transforms = compute_neighbor_centers_and_transforms(wb, swap_tu=True)

    quarter_ur_O = wb.quarters["ur"]
    quarter_lr_O = wb.quarters["lr"]

    # Build the appended neighbor quarters as rotational copies before placement.
    quarter_ll_source = rotate_nodes_z_pi(quarter_ur_O)
    quarter_ul_source = rotate_nodes_z_pi(quarter_lr_O)

    # Appended P contribution for the upper-right module quarter:
    # moving edge V-U is matched to target edge U-V.
    R_OP_module, T_OP_module, neighbor_C_ur_target = contact_edge_quarter_transform(
        quarter_ll_source,
        quarter_ur_O,
        transforms["P"],
    )
    quarter_ll_P = transform_nodes(quarter_ll_source, R_OP_module, T_OP_module)

    # Appended Q contribution for the lower-right module quarter:
    # same reduced contact-edge logic, using the Q displacement.
    R_OQ_module, T_OQ_module, neighbor_C_lr_target = contact_edge_quarter_transform(
        quarter_ul_source,
        quarter_lr_O,
        transforms["Q"],
    )
    quarter_ul_Q = transform_nodes(quarter_ul_source, R_OQ_module, T_OQ_module)

    transforms["module_transform_OP"] = {"R": R_OP_module, "T": T_OP_module, "neighbor_C_target": neighbor_C_ur_target}
    transforms["module_transform_OQ"] = {"R": R_OQ_module, "T": T_OQ_module, "neighbor_C_target": neighbor_C_lr_target}

    # Contact-node indices before merging; local order: C, C_mid, U_mid, U, V.
    contact_errors = {
        "ur_neighbor_V_to_central_U": np.linalg.norm(quarter_ll_P[4] - quarter_ur_O[3]),
        "ur_neighbor_U_to_central_V": np.linalg.norm(quarter_ll_P[3] - quarter_ur_O[4]),
        "ur_neighbor_C_to_P_target": np.linalg.norm(quarter_ll_P[0] - neighbor_C_ur_target),
        "lr_neighbor_V_to_central_U": np.linalg.norm(quarter_ul_Q[4] - quarter_lr_O[3]),
        "lr_neighbor_U_to_central_V": np.linalg.norm(quarter_ul_Q[3] - quarter_lr_O[4]),
        "lr_neighbor_C_to_Q_target": np.linalg.norm(quarter_ul_Q[0] - neighbor_C_lr_target),
    }

    # Merge each central quarter with its compatible neighboring contribution.
    M_ur_quarter_num = build_module_quarter_from_quarters(
        quarter_ur_O,
        quarter_ll_P,
        wb.local_quarter_faces,
        wb.local_quarter_segment_connectivity,
    )
    M_lr_quarter_num = build_module_quarter_from_quarters(
        quarter_lr_O,
        quarter_ul_Q,
        wb.local_quarter_faces,
        wb.local_quarter_segment_connectivity,
    )

    return {
        "transforms": transforms,
        "quarter_ur_O": quarter_ur_O,
        "quarter_lr_O": quarter_lr_O,
        "quarter_ll_P": quarter_ll_P,
        "quarter_ul_Q": quarter_ul_Q,
        "contact_errors": contact_errors,
        "M_ur_quarter_num": M_ur_quarter_num,
        "M_lr_quarter_num": M_lr_quarter_num,
    }


independent_module_quarters_num = compute_independent_right_module_quarters(wb)
M_ur_quarter_num = independent_module_quarters_num["M_ur_quarter_num"]
M_lr_quarter_num = independent_module_quarters_num["M_lr_quarter_num"]
M_ur_num = M_ur_quarter_num["nodes"]
M_lr_num = M_lr_quarter_num["nodes"]

def plot_module_quarter_sandbox(
    module_quarter,
    color=0xE85D5D,
    show_point_labels=True,
    show_face_labels=False,
):
    nodes = np.asarray(module_quarter["nodes"], dtype=np.float32)
    faces = np.asarray(module_quarter["faces"], dtype=np.uint32)

    plot = k3d.plot()
    plot += k3d.mesh(
        nodes,
        faces,
        color=color,
        side="double",
    )
    plot += k3d.points(nodes, color=0x111111, point_size=0.035)

    if show_point_labels:
        for index, point in enumerate(nodes):
            plot += k3d.text(
                str(index),
                position=point.astype(np.float32),
                color=0x111111,
                size=0.45,
            )

    if show_face_labels:
        for face_index, face in enumerate(faces):
            face_center = nodes[face].mean(axis=0)
            plot += k3d.text(
                f"f{face_index}",
                position=face_center.astype(np.float32),
                color=0x111111,
                size=0.35,
            )

    return plot


display_quarter_module = "ur"  # choose "ur" or "lr"

module_quarter_options = {
    "ur": M_ur_quarter_num,
    "lr": M_lr_quarter_num,
}
module_quarter_colors = {
    "ur": 0xE85D5D,
    "lr": 0x4F8FD9,
}
selected_module_quarter = module_quarter_options[display_quarter_module]

plot_module_quarter_sandbox = plot_module_quarter_sandbox(
    selected_module_quarter,
    color=module_quarter_colors[display_quarter_module],
    show_point_labels=True,
    show_face_labels=False,
)


# Build the complete enhanced reference module from the two independent right-side quarters.
def build_full_module_from_independent_quarters(M_ur_quarter_num, M_lr_quarter_num):
    M_ll_quarter_num = rotate_module_quarter_z_pi(M_ur_quarter_num)
    M_ul_quarter_num = rotate_module_quarter_z_pi(M_lr_quarter_num)

    module_quarters_num = {
        "ur": M_ur_quarter_num,
        "lr": M_lr_quarter_num,
        "ll": M_ll_quarter_num,
        "ul": M_ul_quarter_num,
    }

    quarter_order = ["ur", "lr", "ll", "ul"]
    stacked_nodes = []
    stacked_faces = []
    stacked_segments = []
    offset = 0

    for quarter_name in quarter_order:
        data = module_quarters_num[quarter_name]
        stacked_nodes.append(data["nodes"])
        stacked_faces.append(data["faces"] + offset)
        stacked_segments.append(data["segments"] + offset)
        offset += data["nodes"].shape[0]

    stacked_nodes = np.vstack(stacked_nodes)
    stacked_faces = np.vstack(stacked_faces)
    stacked_segments = np.vstack(stacked_segments)

    # Topology-preserving full-module map for the reduced 8-node module quarter.
    # Local order: C, C_mid, U_mid, U, V, neighbor C, neighbor C_mid, neighbor U_mid.
    # Coincident nodes are identified by their geometric role in the full module.
    if all(module_quarters_num[name]["nodes"].shape[0] == 8 for name in quarter_order):
        local_to_global = {
            "ur": [0, 1, 2, 3, 4, 5, 6, 7],
            "lr": [8, 9, 10, 11, 12, 13, 14, 15],
            "ll": [16, 9, 10, 17, 18, 19, 20, 21],
            "ul": [22, 1, 2, 23, 24, 25, 26, 27],
        }
        representative_stack_indices = {
            0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7,
            8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15,
            16: 16, 17: 19, 18: 20, 19: 21, 20: 22, 21: 23,
            22: 24, 23: 27, 24: 28, 25: 29, 26: 30, 27: 31,
        }

        old_to_new = np.empty(stacked_nodes.shape[0], dtype=np.uint32)
        stack_offset = 0
        for quarter_name in quarter_order:
            mapping = np.asarray(local_to_global[quarter_name], dtype=np.uint32)
            old_to_new[stack_offset:stack_offset + 8] = mapping
            stack_offset += 8

        module_nodes_num = np.array([
            stacked_nodes[representative_stack_indices[index]]
            for index in range(28)
        ], dtype=float)
        module_facet_connectivity = old_to_new[stacked_faces].astype(np.uint32)
    else:
        module_nodes_num, module_facet_connectivity, old_to_new = merge_duplicate_nodes(
            stacked_nodes,
            stacked_faces,
            return_mapping=True,
        )

    module_segment_connectivity = deduplicate_segments(old_to_new[stacked_segments])

    return {
        "transforms": independent_module_quarters_num["transforms"],
        "module_quarters_num": module_quarters_num,
        "module_nodes_num": module_nodes_num,
        "module_facet_connectivity": module_facet_connectivity,
        "module_segment_connectivity": module_segment_connectivity,
    }
module = build_full_module_from_independent_quarters(M_ur_quarter_num, M_lr_quarter_num)
M_ll_quarter_num = module["module_quarters_num"]["ll"]
M_ul_quarter_num = module["module_quarters_num"]["ul"]
M_ll_num = M_ll_quarter_num["nodes"]
M_ul_num = M_ul_quarter_num["nodes"]

# Lightweight frame plot used for the topology display without mesh faces.
def add_frame_to_plot(
    points,
    segments,
    point_color=0x111111,
    line_color=0x111111,
    label_color=0x111111,
    point_size=0.035,
    line_width=0.02,
    label_size=0.45,
    show_point_labels=True,
    show_line_labels=False,
):
    points = np.asarray(points, dtype=np.float32)
    segments = np.asarray(segments, dtype=np.uint32)

    plot = k3d.plot()
    plot += k3d.points(points, color=point_color, point_size=point_size)

    for line_index, (i, j) in enumerate(segments):
        line_points = np.vstack([points[i], points[j]]).astype(np.float32)
        plot += k3d.line(line_points, color=line_color, width=line_width)

        if show_line_labels:
            midpoint = 0.5 * (points[i] + points[j])
            plot += k3d.text(
                str(line_index),
                position=midpoint.astype(np.float32),
                color=label_color,
                size=label_size,
            )

    if show_point_labels:
        for index, point in enumerate(points):
            plot += k3d.text(
                str(index),
                position=point.astype(np.float32),
                color=label_color,
                size=label_size,
            )

    return plot


# Final display connectivity for the combined module frame.
def update_display_segments(base_segments, remove_segments=None, add_segments=None):
    segment_set = {
        tuple(sorted((int(i), int(j))))
        for i, j in np.asarray(base_segments, dtype=np.uint32)
        if int(i) != int(j)
    }

    if remove_segments is not None:
        for i, j in remove_segments:
            segment_set.discard(tuple(sorted((int(i), int(j)))))

    if add_segments is not None:
        for i, j in add_segments:
            if int(i) != int(j):
                segment_set.add(tuple(sorted((int(i), int(j)))))

    return np.array(sorted(segment_set), dtype=np.uint32)


module_display_segments_to_remove = np.empty((0, 2), dtype=np.uint32)
module_display_segments_to_add = np.empty((0, 2), dtype=np.uint32)

module_display_segment_connectivity = update_display_segments(
    module["module_segment_connectivity"],
    remove_segments=module_display_segments_to_remove,
    add_segments=module_display_segments_to_add,
)

plot = add_frame_to_plot(
    module["module_nodes_num"],
    module_display_segment_connectivity,
    show_point_labels=True,
    show_line_labels=False,
)


# Assign lower and upper surfaces to the two independent right-side quarters.
def build_finite_thickness_quarter_surfaces(M_ur_num, M_lr_num, h_num=0.08):
    global_z_height_vector = np.array([0.0, 0.0, h_num], dtype=float)
    independent_quarters = {
        "ur": M_ur_num,
        "lr": M_lr_num,
    }
    surfaces = {}

    for quarter_name, nodes in independent_quarters.items():
        lower = np.asarray(nodes, dtype=float)
        surfaces[quarter_name] = {
            "lower": lower,
            "upper": lower + global_z_height_vector,
        }

    return surfaces


def rotate_quarter_surfaces_z_pi(surfaces, source_name, target_name):
    surfaces[target_name] = {
        "lower": rotate_nodes_z_pi(surfaces[source_name]["lower"]),
        "upper": rotate_nodes_z_pi(surfaces[source_name]["upper"]),
    }


# Solve the rotation that best aligns two direction pairs.
def solve_wahba(v1, v2, u1, u2):
    v1_n = v1 / np.linalg.norm(v1)
    v2_n = v2 / np.linalg.norm(v2)
    u1_n = u1 / np.linalg.norm(u1)
    u2_n = u2 / np.linalg.norm(u2)

    H = np.outer(u1_n, v1_n) + np.outer(u2_n, v2_n)
    U, S, Vt = np.linalg.svd(H, full_matrices=True)
    R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt

    return R


# Align the moving quarter rays with the target quarter rays.
def align_lines(l1, l2, g1, g2):
    q1, d1_moving = (np.asarray(x, dtype=float) for x in l1)
    q2, d2_moving = (np.asarray(x, dtype=float) for x in l2)
    p1, d1_target = (np.asarray(x, dtype=float) for x in g1)
    p2, d2_target = (np.asarray(x, dtype=float) for x in g2)

    R = solve_wahba(d1_moving, d2_moving, d1_target, d2_target)

    u1_n = d1_target / np.linalg.norm(d1_target)
    u2_n = d2_target / np.linalg.norm(d2_target)
    I = np.identity(3)
    M1 = I - np.outer(u1_n, u1_n)
    M2 = I - np.outer(u2_n, u2_n)

    q1_rot = R @ q1
    q2_rot = R @ q2
    A = M1 + M2
    b = M1 @ (p1 - q1_rot) + M2 @ (p2 - q2_rot)
    T, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)

    return R, T


def transform_quarter_surfaces(module_quarter_surfaces, R, T):
    transformed = {}
    for quarter_name, surfaces in module_quarter_surfaces.items():
        transformed[quarter_name] = {
            "lower": transform_nodes(surfaces["lower"], R, T),
            "upper": transform_nodes(surfaces["upper"], R, T),
        }
    return transformed


# Select the two crossed boundary rays used for the pairwise alignment.
def get_quarter_alignment_rays(reference_surfaces, moving_surfaces):
    ref_lower = reference_surfaces["lower"]
    ref_upper = reference_surfaces["upper"]
    mov_lower = moving_surfaces["lower"]
    mov_upper = moving_surfaces["upper"]
    C = module_quarter_node_index["C"]
    V = module_quarter_node_index["V"]
    U = module_quarter_node_index["U"]
    neighbor_C = module_quarter_node_index["neighbor_C"]

    # Target rays: lower C -> U, upper V -> appended C.
    # Moving rays: upper appended C -> V, lower U -> C.
    g1 = (ref_lower[C], ref_lower[U] - ref_lower[C])
    g2 = (ref_upper[V], ref_upper[neighbor_C] - ref_upper[V])
    l1 = (mov_upper[neighbor_C], mov_upper[V] - mov_upper[neighbor_C])
    l2 = (mov_lower[U], mov_lower[C] - mov_lower[U])

    return l1, l2, g1, g2


# Each selected quarter relation pairs a reference quarter with its moving counterpart.
compatible_quarter_pairs = {
    "ur": ("ur", "ll"),
    "ul": ("ul", "lr"),
    "ll": ("ll", "ur"),
    "lr": ("lr", "ul"),
}


def get_pairwise_alignment_rays(module_quarter_surfaces, quarter_relation):
    reference_name, moving_name = compatible_quarter_pairs[quarter_relation]
    l1, l2, g1, g2 = get_quarter_alignment_rays(
        module_quarter_surfaces[reference_name],
        module_quarter_surfaces[moving_name],
    )
    return l1, l2, g1, g2, reference_name, moving_name


# Apply one ray-based rigid placement to lower and upper surfaces together.
def place_pairwise_quarter_relation(module_quarter_surfaces, quarter_relation):
    l1, l2, g1, g2, reference_name, moving_name = get_pairwise_alignment_rays(module_quarter_surfaces, quarter_relation)
    R, T = align_lines(l1, l2, g1, g2)

    l1_placed = (R @ l1[0] + T, R @ l1[1])
    l2_placed = (R @ l2[0] + T, R @ l2[1])

    return {
        "quarter_relation": quarter_relation,
        "reference_name": reference_name,
        "moving_name": moving_name,
        "R": R,
        "T": T,
        "l1_placed": l1_placed,
        "l2_placed": l2_placed,
        "g1": g1,
        "g2": g2,
        "placed_surfaces": transform_quarter_surfaces(module_quarter_surfaces, R, T),
    }


h_num = wb.h_num
module_quarter_surfaces_num = build_finite_thickness_quarter_surfaces(
    M_ur_num,
    M_lr_num,
    h_num=h_num,
)
rotate_quarter_surfaces_z_pi(module_quarter_surfaces_num, "ur", "ll")
rotate_quarter_surfaces_z_pi(module_quarter_surfaces_num, "lr", "ul")

pairwise_placement_results_num = {
    quarter_relation: place_pairwise_quarter_relation(module_quarter_surfaces_num, quarter_relation)
    for quarter_relation in ["ur", "ul", "ll", "lr"]
}




def add_ray_to_plot(plot, start, direction, color, label, width=0.018, label_size=0.42):
    start = np.asarray(start, dtype=np.float32)
    direction = np.asarray(direction, dtype=np.float32)
    end = start + direction

    plot += k3d.line(
        np.vstack([start, end]).astype(np.float32),
        color=color,
        width=width,
    )
    plot += k3d.text(
        label,
        position=start.astype(np.float32),
        color=color,
        size=label_size,
    )


def add_point_to_plot(plot, point, color, label, point_size=0.035, label_size=0.42):
    point = np.asarray(point, dtype=np.float32)

    plot += k3d.points(
        point.reshape(1, 3).astype(np.float32),
        color=color,
        point_size=point_size,
    )
    plot += k3d.text(
        label,
        position=point.astype(np.float32),
        color=color,
        size=label_size,
    )


# Display the target rays, the moving rays, and the placed moving rays.
def plot_pairwise_ray_alignment(pairwise_placement_result):
    l1, l2, g1, g2, _, _ = get_pairwise_alignment_rays(
        module_quarter_surfaces_num,
        pairwise_placement_result["quarter_relation"],
    )
    q1, w1_prime = l1
    q2, w2_prime = l2
    p1, u1 = g1
    p2, u2 = g2
    q1_placed, w1_placed = pairwise_placement_result["l1_placed"]
    q2_placed, w2_placed = pairwise_placement_result["l2_placed"]

    plot = k3d.plot(grid_visible=True)

    for point, color, label in [
        (p1, 0xff0000, "p1"),
        (p2, 0xff0000, "p2"),
        (q1, 0x0000ff, "q1"),
        (q2, 0x0000ff, "q2"),
        (q1_placed, 0x0080ff, "q1*"),
        (q2_placed, 0x0080ff, "q2*"),
    ]:
        add_point_to_plot(plot, point, color, label)

    for start, direction, color, label in [
        (p1, u1, 0xff0000, "u1"),
        (p2, u2, 0xff0000, "u2"),
        (q1, w1_prime, 0x0000ff, "w1'"),
        (q2, w2_prime, 0x0000ff, "w2'"),
        (q1_placed, w1_placed, 0x0080ff, "Rw1'"),
        (q2_placed, w2_placed, 0x0080ff, "Rw2'"),
    ]:
        add_ray_to_plot(plot, start, direction, color, label)

    return plot


ray_alignment_relation = "ur"  # choose "ur", "ul", "ll", or "lr"
plot = plot_pairwise_ray_alignment(pairwise_placement_results_num[ray_alignment_relation])


# Slit-generating patch: upper triangle plus lower triangle around V, C_app, and U.
slit_generating_node_indices = {
    "V": module_quarter_node_index["V"],
    "C_app": module_quarter_node_index["neighbor_C"],
    "U": module_quarter_node_index["U"],
}


def build_slit_generating_patch(module_quarter_surfaces):
    lower = module_quarter_surfaces["lower"]
    upper = module_quarter_surfaces["upper"]
    V = slit_generating_node_indices["V"]
    C_app = slit_generating_node_indices["C_app"]
    U = slit_generating_node_indices["U"]

    return np.array([
        upper[V], upper[C_app], upper[U],
        lower[V], lower[C_app], lower[U],
    ], dtype=float)


def build_slit_generating_patch_pair(module_quarter_surfaces, pairwise_placement_result):
    reference_name = pairwise_placement_result["reference_name"]
    moving_name = pairwise_placement_result["moving_name"]

    X_ref = build_slit_generating_patch(module_quarter_surfaces[reference_name])
    X_mov = build_slit_generating_patch(pairwise_placement_result["placed_surfaces"][moving_name])

    return {
        "reference_name": reference_name,
        "moving_name": moving_name,
        "X_ref": X_ref,
        "X_mov": X_mov,
    }


def plot_slit_generating_patches(slit_patch_pair, slit_patch_connectivity):
    X_ref = slit_patch_pair["X_ref"]
    X_mov = slit_patch_pair["X_mov"]

    plot = k3d.plot(grid_visible=True)

    plot += k3d.mesh(
        X_ref.astype(np.float32),
        slit_patch_connectivity.astype(np.uint32),
        color=0xff4d4d,
        opacity=0.55,
        side="double",
    )
    plot += k3d.mesh(
        X_mov.astype(np.float32),
        slit_patch_connectivity.astype(np.uint32),
        color=0x3288ff,
        opacity=0.55,
        side="double",
    )

    plot += k3d.points(X_ref.astype(np.float32), color=0xff0000, point_size=0.035)
    plot += k3d.points(X_mov.astype(np.float32), color=0x0000ff, point_size=0.035)

    return plot


# Two triangular facets are stored in one patch: lower and upper.
slit_patch_connectivity = np.array([[3, 4, 5], [0, 1, 2]], dtype=np.uint32)
slit_generating_patches_num = {
    quarter_relation: build_slit_generating_patch_pair(
        module_quarter_surfaces_num,
        pairwise_placement_results_num[quarter_relation],
    )
    for quarter_relation in ["ur", "lr"]
}

slit_relation = "ur"  # choose "ur" or "lr"
plot = plot_slit_generating_patches(
    slit_generating_patches_num[slit_relation],
    slit_patch_connectivity,
)


def unit(v, eps=1e-12):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < eps:
        return np.zeros_like(v)
    return v / n


def triangle_unit_normal(tri, eps=1e-12):
    tri = np.asarray(tri, dtype=float)
    return unit(np.cross(tri[1] - tri[0], tri[2] - tri[0]), eps)


def point_in_triangle(p, tri, eps=1e-10):
    v0, v1, v2 = np.asarray(tri, dtype=float)
    u = v1 - v0
    v = v2 - v0
    w = np.asarray(p, dtype=float) - v0

    uu = np.dot(u, u)
    uv = np.dot(u, v)
    vv = np.dot(v, v)
    wu = np.dot(w, u)
    wv = np.dot(w, v)
    denom = uu * vv - uv * uv

    if abs(denom) < eps:
        return False

    r = (vv * wu - uv * wv) / denom
    s = (uu * wv - uv * wu) / denom

    return (r >= -eps) and (s >= -eps) and (r + s <= 1 + eps)


def edge_plane_intersections(tri, n_plane, p_plane, eps=1e-10):
    tri = np.asarray(tri, dtype=float)
    points = []

    for c1, c2 in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]:
        d1 = np.dot(n_plane, c1 - p_plane)
        d2 = np.dot(n_plane, c2 - p_plane)

        if abs(d1) <= eps and abs(d2) <= eps:
            points.extend([c1, c2])
            continue
        if d1 * d2 < -eps:
            eta = d1 / (d1 - d2)
            points.append(c1 + eta * (c2 - c1))
        if abs(d1) <= eps:
            points.append(c1)
        if abs(d2) <= eps:
            points.append(c2)

    return points


def intersect_triangle_pair(tri_a, tri_b, eps=1e-10, ref_idx=0):
    tri_a = np.asarray(tri_a, dtype=float)
    tri_b = np.asarray(tri_b, dtype=float)
    n_a = triangle_unit_normal(tri_a)
    n_b = triangle_unit_normal(tri_b)
    direction = np.cross(n_a, n_b)

    if np.linalg.norm(direction) < eps:
        return None

    candidates = (
        edge_plane_intersections(tri_a, n_b, tri_b[0], eps)
        + edge_plane_intersections(tri_b, n_a, tri_a[0], eps)
    )

    inside = []
    for point in candidates:
        if point_in_triangle(point, tri_a, eps) and point_in_triangle(point, tri_b, eps):
            if not any(np.linalg.norm(point - other) < 1e-8 for other in inside):
                inside.append(point)

    if len(inside) < 2:
        return None

    inside.sort(key=lambda point: np.dot(point, direction))
    s_start = inside[0]
    s_end = inside[-1]

    if np.linalg.norm(s_start - tri_a[ref_idx]) > np.linalg.norm(s_end - tri_a[ref_idx]):
        s_start, s_end = s_end, s_start

    return s_start, s_end


def compute_triangle_patch_intersections(
    points_a,
    conn_a,
    points_b,
    conn_b,
    eps=1e-10,
    reference_direction=None,
    alpha=1.0,
):
    points_a = np.asarray(points_a, dtype=float)
    points_b = np.asarray(points_b, dtype=float)
    conn_a = np.asarray(conn_a, dtype=np.uint32)
    conn_b = np.asarray(conn_b, dtype=np.uint32)

    all_segment_points = []
    directions = []
    ref_direction = unit(reference_direction) if reference_direction is not None else None

    for ia in range(len(conn_a)):
        for ib in range(len(conn_b)):
            segment = intersect_triangle_pair(points_a[conn_a[ia]], points_b[conn_b[ib]], eps=eps)
            if segment is None:
                continue

            s_start, s_full_end = segment
            segment_vector = s_full_end - s_start
            if np.linalg.norm(segment_vector) < eps:
                continue

            direction = unit(segment_vector)
            if ref_direction is None:
                ref_direction = direction

            if np.dot(direction, ref_direction) > 0:
                direction = -direction
                s_start, s_full_end = s_full_end, s_start

            s_end = s_start + alpha * (s_full_end - s_start)
            directions.append(direction)
            all_segment_points.extend([s_start, s_end])

    return np.asarray(all_segment_points, dtype=float), np.asarray(directions, dtype=float)


def compute_slit_intersections(slit_generating_patches_num, slit_patch_connectivity, alpha=0.5):
    intersections = {}

    for quarter_relation, patch_pair in slit_generating_patches_num.items():
        slit_points, directions = compute_triangle_patch_intersections(
            patch_pair["X_ref"],
            slit_patch_connectivity,
            patch_pair["X_mov"],
            slit_patch_connectivity,
            alpha=alpha,
        )
        intersections[quarter_relation] = {
            "points": slit_points,
            "directions": directions,
        }

    return intersections


def plot_slit_intersections(points_a, conn_a, points_b, conn_b, segment_points=None):
    points_a = np.asarray(points_a, dtype=np.float32)
    points_b = np.asarray(points_b, dtype=np.float32)
    conn_a = np.asarray(conn_a, dtype=np.uint32)
    conn_b = np.asarray(conn_b, dtype=np.uint32)

    plot = k3d.plot(grid_visible=True)
    plot += k3d.mesh(points_a, conn_a, color=0xff7043, opacity=0.28, side="double")
    plot += k3d.mesh(points_b, conn_b, color=0x1565c0, opacity=0.28, side="double")
    plot += k3d.points(points_a, color=0xff7043, point_size=0.025)
    plot += k3d.points(points_b, color=0x1565c0, point_size=0.025)

    if segment_points is not None and len(segment_points) >= 2:
        segment_points = np.asarray(segment_points, dtype=np.float32)
        for i in range(0, len(segment_points), 2):
            plot += k3d.line(
                segment_points[i:i + 2].astype(np.float32),
                color=0xaa00ff,
                width=0.015,
            )
            plot += k3d.points(
                segment_points[i:i + 2].astype(np.float32),
                color=0x00aa00,
                point_size=0.028,
            )

    return plot


alpha_slit_num = 0.5
slit_intersections_num = compute_slit_intersections(
    slit_generating_patches_num,
    slit_patch_connectivity,
    alpha=alpha_slit_num,
)

intersection_relation = "ur"  # choose "ur" or "lr"
plot = plot_slit_intersections(
    slit_generating_patches_num[intersection_relation]["X_ref"],
    slit_patch_connectivity,
    slit_generating_patches_num[intersection_relation]["X_mov"],
    slit_patch_connectivity,
    slit_intersections_num[intersection_relation]["points"],
)


def merge_repeated_segment_endpoints(segment_points, tolerance=1e-8):
    segment_points = np.asarray(segment_points, dtype=float)

    if segment_points.size == 0:
        return (
            np.empty((0, 3), dtype=float),
            np.empty((0, 2), dtype=np.uint32),
        )

    unique_points = []
    old_to_new = []

    for point in segment_points:
        match_index = None
        for unique_index, unique_point in enumerate(unique_points):
            if np.linalg.norm(point - unique_point) < tolerance:
                match_index = unique_index
                break

        if match_index is None:
            match_index = len(unique_points)
            unique_points.append(point)

        old_to_new.append(match_index)

    old_to_new = np.asarray(old_to_new, dtype=np.uint32)
    segment_connectivity = old_to_new.reshape((-1, 2))

    return np.asarray(unique_points, dtype=float), segment_connectivity


def build_slit_segment_nodes(slit_intersections_num, tolerance=1e-8):
    slit_segment_nodes = {}

    for quarter_relation, data in slit_intersections_num.items():
        points, connectivity = merge_repeated_segment_endpoints(data["points"], tolerance=tolerance)
        slit_segment_nodes[quarter_relation] = {
            "points": points,
            "segment_connectivity": connectivity,
            "directions": data["directions"],
        }

    return slit_segment_nodes


slit_segment_nodes_num = build_slit_segment_nodes(slit_intersections_num)


def classify_slit_points_by_reference_surface(slit_points, slit_generating_patch_pair, eps=1e-8):
    X_ref = slit_generating_patch_pair["X_ref"]
    lower_triangle = X_ref[[3, 4, 5]]
    upper_triangle = X_ref[[0, 1, 2]]
    n_lower = triangle_unit_normal(lower_triangle)
    n_upper = triangle_unit_normal(upper_triangle)

    lower_points = []
    upper_points = []

    for point in np.asarray(slit_points, dtype=float):
        d_lower = abs(np.dot(point - lower_triangle[0], n_lower))
        d_upper = abs(np.dot(point - upper_triangle[0], n_upper))

        if d_lower <= d_upper + eps:
            lower_points.append(point)
        else:
            upper_points.append(point)

    return np.asarray(lower_points, dtype=float), np.asarray(upper_points, dtype=float)


def append_new_points(base_points, candidate_points, tolerance=1e-8):
    base_points = np.asarray(base_points, dtype=float)
    candidate_points = np.asarray(candidate_points, dtype=float)
    updated_points = [point.copy() for point in base_points]

    for candidate in candidate_points:
        if any(np.linalg.norm(candidate - point) < tolerance for point in updated_points):
            continue
        updated_points.append(candidate.copy())

    return np.asarray(updated_points, dtype=float)


# Local order used by the slit-aware connectivity definition.
lower_slit_node_order = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 10], dtype=np.uint32)
upper_slit_node_order = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 11, 10], dtype=np.uint32)


def insert_slit_nodes_in_independent_quarters(
    module_quarter_surfaces,
    slit_generating_patches_num,
    slit_segment_nodes_num,
):
    slitted = {}

    for quarter_relation in ["ur", "lr"]:
        lower_slit_points, upper_slit_points = classify_slit_points_by_reference_surface(
            slit_segment_nodes_num[quarter_relation]["points"],
            slit_generating_patches_num[quarter_relation],
        )
        lower_nodes = append_new_points(
            module_quarter_surfaces[quarter_relation]["lower"],
            lower_slit_points,
        )
        upper_nodes = append_new_points(
            module_quarter_surfaces[quarter_relation]["upper"],
            upper_slit_points,
        )

        slitted[quarter_relation] = {
            "lower": lower_nodes[lower_slit_node_order],
            "upper": upper_nodes[upper_slit_node_order],
            "lower_slit_points": lower_slit_points,
            "upper_slit_points": upper_slit_points,
        }

    return slitted


slitted_quarter_surfaces_num = insert_slit_nodes_in_independent_quarters(
    module_quarter_surfaces_num,
    slit_generating_patches_num,
    slit_segment_nodes_num,
)



fold_lines_module_quarter_connectivity = np.array([
    [0, 1], [0, 3], [0, 4], [1, 2],
    [2, 3], [3, 4], [3, 5], [4, 5],
    [4, 7], [5, 6], [6, 7],
], dtype=np.uint32)

# Lower-surface fold-line connectivity after opening the slit.
fold_lines_lower_slit_connectivity = np.array([
    [0, 1], [0, 3], [0, 4], [1, 2],
    [2, 3], [4, 5], [4, 7], [5, 6], [6, 7],
    [4, 10], [10, 3], [10, 8], [8, 9], [9, 5],
], dtype=np.uint32)

# Upper-surface fold-line connectivity after opening the slit.
fold_lines_upper_slit_connectivity = np.array([
    [0, 1], [0, 3], [0, 4], [1, 2],
    [2, 3], [3, 4], [4, 5], [4, 7], [5, 6], [6, 7],
    [3, 11], [11, 10], [10, 8], [8, 9], [9, 5],
], dtype=np.uint32)


def build_slit_aware_quarter_connectivity():
    connectivity = {}
    for quarter_relation in ["ur", "lr"]:
        connectivity[quarter_relation] = {
            "base_segment_connectivity": fold_lines_module_quarter_connectivity.copy(),
            "lower_base_open_connectivity": fold_lines_lower_slit_connectivity[:9].copy(),
            "upper_base_open_connectivity": fold_lines_upper_slit_connectivity[:10].copy(),
            "lower_slit_segment_connectivity": fold_lines_lower_slit_connectivity[9:].copy(),
            "upper_slit_segment_connectivity": fold_lines_upper_slit_connectivity[10:].copy(),
            "lower_segment_connectivity": fold_lines_lower_slit_connectivity.copy(),
            "upper_segment_connectivity": fold_lines_upper_slit_connectivity.copy(),
        }
    return connectivity


slitted_quarter_connectivity_num = build_slit_aware_quarter_connectivity()


# Combined node order: lower nodes first, followed by upper nodes.
vertical_connections_slit_definition = np.array([
    [0, 11], [1, 12], [2, 13], [3, 14],
    [4, 15], [5, 16], [6, 17], [7, 18],
    [8, 19], [9, 20], [10, 21], [3, 22],
], dtype=np.uint32)


def build_combined_slitted_quarter(
    slitted_quarter_surfaces_num,
    slitted_quarter_connectivity_num,
    quarter_relation="ur",
):
    lower_nodes = slitted_quarter_surfaces_num[quarter_relation]["lower"]
    upper_nodes = slitted_quarter_surfaces_num[quarter_relation]["upper"]
    lower_connectivity = slitted_quarter_connectivity_num[quarter_relation]["lower_segment_connectivity"]
    upper_connectivity = slitted_quarter_connectivity_num[quarter_relation]["upper_segment_connectivity"]

    combined_nodes = np.vstack([lower_nodes, upper_nodes])
    n_lower = len(lower_nodes)
    vertical_connections = vertical_connections_slit_definition.copy()
    combined_connectivity = np.vstack([
        lower_connectivity,
        upper_connectivity + n_lower,
        vertical_connections,
    ]).astype(np.uint32)

    return {
        "nodes": combined_nodes,
        "connectivity": combined_connectivity,
        "n_lower": n_lower,
        "vertical_connections": vertical_connections,
    }


def format_node_label(index):
    return str(int(index))


def add_fold_lines_to_plot(
    points,
    fold_lines,
    plot=None,
    show_points=True,
    show_lines=True,
    show_point_labels=False,
    show_line_labels=False,
    show_arrows=False,
    show_normals=False,
    line_color=0x000000,
    line_label_color=0x000000,
    point_color=0xff000f,
    point_label_color=0xff000f,
    point_size=0.025,
    line_width=0.008,
):
    points = np.asarray(points, dtype=np.float32)
    fold_lines = np.asarray(fold_lines, dtype=np.uint32)
    if plot is None:
        plot = k3d.plot(grid_visible=True)

    if show_points:
        plot += k3d.points(points, color=point_color, point_size=point_size)

    if show_lines:
        for line_index, (i, j) in enumerate(fold_lines):
            segment = np.vstack([points[i], points[j]]).astype(np.float32)
            plot += k3d.line(segment, color=line_color, width=line_width)

            if show_line_labels:
                midpoint = 0.5 * (points[i] + points[j])
                plot += k3d.text(
                    f"{format_node_label(i)}--{format_node_label(j)}",
                    position=midpoint.astype(np.float32),
                    color=line_label_color,
                    size=0.35,
                )

    if show_point_labels:
        for point_index, point in enumerate(points):
            plot += k3d.text(
                format_node_label(point_index),
                position=point.astype(np.float32),
                color=point_label_color,
                size=0.5,
            )

    return plot


combined_slit_relation = "ur"  # choose "ur" or "lr"
combined_slitted_quarter_num = build_combined_slitted_quarter(
    slitted_quarter_surfaces_num,
    slitted_quarter_connectivity_num,
    quarter_relation=combined_slit_relation,
)

X_slitted_quarter_num = combined_slitted_quarter_num["nodes"]
fold_lines_slitted_quarter_connectivity_num = combined_slitted_quarter_num["connectivity"]

plot_combined = add_fold_lines_to_plot(
    points=X_slitted_quarter_num,
    fold_lines=fold_lines_slitted_quarter_connectivity_num,
    show_points=True,
    show_lines=True,
    show_point_labels=True,
    show_line_labels=False,
    show_arrows=False,
    show_normals=False,
    line_color=0x000000,
    line_label_color=0x000000,
    point_color=0xff000f,
    point_label_color=0xff000f,
)



def rotate_slitted_quarter_surfaces_z_pi(slitted_surfaces):
    return {
        "lower": rotate_nodes_z_pi(slitted_surfaces["lower"]),
        "upper": rotate_nodes_z_pi(slitted_surfaces["upper"]),
    }


def build_combined_slitted_quarter_from_surfaces(slitted_surfaces, slitted_quarter_connectivity_num, topology_relation):
    lower_nodes = slitted_surfaces["lower"]
    upper_nodes = slitted_surfaces["upper"]
    lower_connectivity = slitted_quarter_connectivity_num[topology_relation]["lower_segment_connectivity"]
    upper_connectivity = slitted_quarter_connectivity_num[topology_relation]["upper_segment_connectivity"]

    combined_nodes = np.vstack([lower_nodes, upper_nodes])
    n_lower = len(lower_nodes)
    vertical_connections = vertical_connections_slit_definition.copy()
    combined_connectivity = np.vstack([
        lower_connectivity,
        upper_connectivity + n_lower,
        vertical_connections,
    ]).astype(np.uint32)

    return {
        "nodes": combined_nodes,
        "connectivity": combined_connectivity,
        "n_lower": n_lower,
        "vertical_connections": vertical_connections,
    }


def build_interlocked_slitted_quarter_pair(quarter_relation):
    reference_name = pairwise_placement_results_num[quarter_relation]["reference_name"]
    moving_name = pairwise_placement_results_num[quarter_relation]["moving_name"]
    R = pairwise_placement_results_num[quarter_relation]["R"]
    v = pairwise_placement_results_num[quarter_relation]["T"]

    reference_relation = reference_name
    moving_relation = "ur" if moving_name == "ll" else "lr"

    reference_quarter = build_combined_slitted_quarter_from_surfaces(
        slitted_quarter_surfaces_num[reference_name],
        slitted_quarter_connectivity_num,
        topology_relation=reference_relation,
    )

    moving_rotated_surfaces = rotate_slitted_quarter_surfaces_z_pi(
        slitted_quarter_surfaces_num[moving_relation],
    )
    moving_quarter = build_combined_slitted_quarter_from_surfaces(
        moving_rotated_surfaces,
        slitted_quarter_connectivity_num,
        topology_relation=moving_relation,
    )
    moving_quarter["nodes"] = transform_nodes(moving_quarter["nodes"], R, v)

    return {
        "reference_name": reference_name,
        "moving_name": moving_name,
        "reference": reference_quarter,
        "moving": moving_quarter,
    }


interlock_relation = "ur"  # choose "ur" or "lr"
interlocked_slitted_quarter_pair_num = build_interlocked_slitted_quarter_pair(interlock_relation)

X_reference_slitted_quarter_num = interlocked_slitted_quarter_pair_num["reference"]["nodes"]
X_moving_slitted_quarter_num = interlocked_slitted_quarter_pair_num["moving"]["nodes"]
fold_lines_slitted_interlock_connectivity_num = interlocked_slitted_quarter_pair_num["reference"]["connectivity"]

plot_slitted_interlock = add_fold_lines_to_plot(
    points=X_reference_slitted_quarter_num,
    fold_lines=fold_lines_slitted_interlock_connectivity_num,
    show_points=True,
    show_lines=True,
    show_point_labels=True,
    show_line_labels=False,
    show_arrows=False,
    show_normals=False,
    line_color=0xff0000,
    point_color=0xff0000,
    point_label_color=0xff0000,
)

plot_slitted_interlock = add_fold_lines_to_plot(
    plot=plot_slitted_interlock,
    points=X_moving_slitted_quarter_num,
    fold_lines=fold_lines_slitted_interlock_connectivity_num,
    show_points=True,
    show_lines=True,
    show_point_labels=True,
    show_line_labels=False,
    show_arrows=False,
    show_normals=False,
    line_color=0x0000ff,
    point_color=0x0000ff,
    point_label_color=0x0000ff,
)



ordinary_slitted_quarter_pairs_num = {
    quarter_relation: build_interlocked_slitted_quarter_pair(quarter_relation)
    for quarter_relation in ["ur", "lr"]
}


def compatible_placement(points, quarter_relation):
    R = pairwise_placement_results_num[quarter_relation]["R"]
    v = pairwise_placement_results_num[quarter_relation]["T"]
    return transform_nodes(rotate_nodes_z_pi(points), R, v)


h_global_vector_num = np.array([0.0, 0.0, wb.h_num], dtype=float)


def unit_vector(vector, eps=1e-12):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm < eps:
        raise ValueError("cannot normalize a nearly zero vector")
    return vector / norm


def perpendicular_foot_on_line(point, line_start, line_end, eps=1e-12):
    point = np.asarray(point, dtype=float)
    line_start = np.asarray(line_start, dtype=float)
    line_end = np.asarray(line_end, dtype=float)
    line_vector = line_end - line_start
    line_length_sq = np.dot(line_vector, line_vector)
    if line_length_sq < eps:
        raise ValueError("cannot use a nearly zero-length guide line")
    parameter = np.dot(point - line_start, line_vector) / line_length_sq
    return line_start + parameter * line_vector


def line_intersection_point(line_a_start, line_a_direction, line_b_start, line_b_direction, eps=1e-12):
    line_a_start = np.asarray(line_a_start, dtype=float)
    line_b_start = np.asarray(line_b_start, dtype=float)
    d_a = unit_vector(line_a_direction)
    d_b = unit_vector(line_b_direction)
    system = np.column_stack([d_a, -d_b])
    if np.linalg.matrix_rank(system) < 2:
        raise ValueError("intersection lines are parallel or nearly parallel")
    parameters, _, _, _ = np.linalg.lstsq(system, line_b_start - line_a_start, rcond=None)
    point_a = line_a_start + parameters[0] * d_a
    point_b = line_b_start + parameters[1] * d_b
    return 0.5 * (point_a + point_b)


def parallel_error(vector, direction):
    return float(np.linalg.norm(np.cross(unit_vector(vector), unit_vector(direction))))


def guide_family_from_delta_beta(delta_beta_value):
    return "lr" if delta_beta_value >= 0.0 else "ur"


selected_extension_guide_family_num = guide_family_from_delta_beta(wb.delta_beta_num)


def compatible_15_18_guide_endpoints(quarter_relation):
    nodes = ordinary_slitted_quarter_pairs_num[quarter_relation]["moving"]["nodes"]
    return nodes[15].copy(), nodes[18].copy()


selected_guide_start_num, selected_guide_end_num = compatible_15_18_guide_endpoints(
    selected_extension_guide_family_num
)


def selected_boundary_line_for_relation(quarter_relation):
    if quarter_relation == selected_extension_guide_family_num:
        return {
            "start": selected_guide_start_num.copy(),
            "end": selected_guide_end_num.copy(),
            "source": selected_extension_guide_family_num,
        }
    return {
        "start": rotate_z_pi(selected_guide_start_num),
        "end": rotate_z_pi(selected_guide_end_num),
        "source": "R_z(pi) of {}".format(selected_extension_guide_family_num),
    }


selected_boundary_lines_num = {
    quarter_relation: selected_boundary_line_for_relation(quarter_relation)
    for quarter_relation in ["ur", "lr"]
}


def preliminary_node_23_for_relation(quarter_relation):
    ordinary_pair = ordinary_slitted_quarter_pairs_num[quarter_relation]
    X_Ia = ordinary_pair["reference"]["nodes"]
    guide = selected_boundary_lines_num[quarter_relation]
    return perpendicular_foot_on_line(
        X_Ia[3],
        guide["start"],
        guide["end"],
    )


preliminary_node_23_num = {
    quarter_relation: preliminary_node_23_for_relation(quarter_relation)
    for quarter_relation in ["ur", "lr"]
}


def boundary_counterpart_node_23(quarter_relation):
    if quarter_relation == "ur":
        return rotate_z_pi(preliminary_node_23_num["lr"])
    if quarter_relation == "lr":
        return rotate_z_pi(preliminary_node_23_num["ur"])
    raise ValueError("expected quarter relation 'ur' or 'lr'")


def node_2_for_relation(quarter_relation):
    X_Ia = ordinary_slitted_quarter_pairs_num[quarter_relation]["reference"]["nodes"]
    node_23 = preliminary_node_23_num[quarter_relation]
    counterpart_23 = boundary_counterpart_node_23(quarter_relation)
    return line_intersection_point(
        X_Ia[1],
        X_Ia[2] - X_Ia[1],
        node_23,
        counterpart_23 - node_23,
    )



preliminary_node_2_num = {
    quarter_relation: node_2_for_relation(quarter_relation)
    for quarter_relation in ["ur", "lr"]
}


def build_node_18_from_compatible_ray(X_Ia_original, X_Ia_extended, X_Ib):
    compatible_1_2_direction = X_Ib[2] - X_Ib[1]
    reference_15_18_direction = X_Ia_original[18] - X_Ia_original[15]
    return line_intersection_point(
        X_Ia_extended[17],
        compatible_1_2_direction,
        X_Ia_original[15],
        reference_15_18_direction,
    )



def build_node_18_by_matching_segment_length(X_Ia_original, matched_length):
    reference_15_18_direction = unit_vector(X_Ia_original[18] - X_Ia_original[15])
    return X_Ia_original[15] + matched_length * reference_15_18_direction


def build_extended_slitted_quarter_pair(quarter_relation, matched_node_18_length=None):
    if quarter_relation not in ["ur", "lr"]:
        raise ValueError("expected quarter relation 'ur' or 'lr'")

    ordinary_pair = ordinary_slitted_quarter_pairs_num[quarter_relation]
    X_Ia = ordinary_pair["reference"]["nodes"]
    X_Ib = ordinary_pair["moving"]["nodes"]
    base_connectivity = ordinary_pair["reference"]["connectivity"]

    X_Ia_extended = X_Ia.copy()
    X_Ia_extended[16] = X_Ib[0]
    X_Ia_extended[5] = X_Ia_extended[16] - h_global_vector_num
    X_Ia_extended[17] = X_Ib[1]
    X_Ia_extended[6] = X_Ia_extended[17] - h_global_vector_num

    X_Ia_extended[2] = preliminary_node_2_num[quarter_relation]
    X_Ia_extended[13] = X_Ia_extended[2] + h_global_vector_num

    if matched_node_18_length is None:
        X_Ia_extended[18] = build_node_18_from_compatible_ray(
            X_Ia,
            X_Ia_extended,
            X_Ib,
        )
    else:
        X_Ia_extended[18] = build_node_18_by_matching_segment_length(
            X_Ia,
            matched_node_18_length,
        )
    X_Ia_extended[7] = X_Ia_extended[18] - h_global_vector_num

    X_Ia_extended[20] = X_Ib[4]
    X_Ia_extended[9] = X_Ia[9] + (X_Ib[4] - X_Ia[20])

    X_Ia_extended = np.vstack([X_Ia_extended, preliminary_node_23_num[quarter_relation]])

    Ia_expanded = base_connectivity.copy()
    Ia_expanded[4] = [2, 23]
    Ia_expanded = np.vstack([Ia_expanded, [3, 23]])
    X_Ia_extended = np.vstack([X_Ia_extended, X_Ia_extended[23] + h_global_vector_num])
    Ia_expanded = np.vstack([Ia_expanded, [14, 24]])
    Ia_expanded[18] = [13, 24]
    Ia_expanded = np.vstack([Ia_expanded, [23, 24]])
    X_Ia_extended = np.vstack([
        X_Ia_extended,
        X_Ia_extended[22] + (X_Ia_extended[24] - X_Ia_extended[14]),
    ])
    Ia_expanded = np.vstack([Ia_expanded, [22, 25], [25, 23], [25, 24]])

    X_Ib_extended = compatible_placement(X_Ia_extended, quarter_relation)

    return {
        "quarter_relation": quarter_relation,
        "reference_name": ordinary_pair["reference_name"],
        "moving_name": ordinary_pair["moving_name"],
        "X_Ia": X_Ia,
        "X_Ib": X_Ib,
        "normal_connectivity": base_connectivity,
        "X_Ia_extended": X_Ia_extended,
        "X_Ib_extended": X_Ib_extended,
        "connectivity": Ia_expanded,
        "selected_boundary_line": {
            "start": selected_boundary_lines_num[quarter_relation]["start"].copy(),
            "end": selected_boundary_lines_num[quarter_relation]["end"].copy(),
            "source": selected_boundary_lines_num[quarter_relation]["source"],
        },
    }


guiding_node_18_relation_num = selected_extension_guide_family_num
matched_node_18_relation_num = "ur" if guiding_node_18_relation_num == "lr" else "lr"

extended_slitted_quarter_pairs_work_num = {}
extended_slitted_quarter_pairs_work_num[guiding_node_18_relation_num] = build_extended_slitted_quarter_pair(
    guiding_node_18_relation_num,
)
selected_node_18_segment_length_num = np.linalg.norm(
    extended_slitted_quarter_pairs_work_num[guiding_node_18_relation_num]["X_Ia_extended"][18]
    - extended_slitted_quarter_pairs_work_num[guiding_node_18_relation_num]["X_Ia_extended"][15]
)
extended_slitted_quarter_pairs_work_num[matched_node_18_relation_num] = build_extended_slitted_quarter_pair(
    matched_node_18_relation_num,
    matched_node_18_length=selected_node_18_segment_length_num,
)

extended_slitted_quarter_pairs_num = {
    quarter_relation: extended_slitted_quarter_pairs_work_num[quarter_relation]
    for quarter_relation in ["ur", "lr"]
}

extended_reference_relation = "lr"  # choose "ur" or "lr"
extended_reference_result_num = extended_slitted_quarter_pairs_num[extended_reference_relation]
X_Ia = extended_reference_result_num["X_Ia"]
X_Ib = extended_reference_result_num["X_Ib"]
X_Ia_extended = extended_reference_result_num["X_Ia_extended"]
Ia_expanded = extended_reference_result_num["connectivity"]

plot_extended = add_fold_lines_to_plot(
    points=X_Ia_extended,
    fold_lines=Ia_expanded,
    show_points=True,
    show_lines=True,
    show_point_labels=True,
    show_line_labels=False,
    show_arrows=False,
    show_normals=False,
    line_color=0xff0000,
    point_color=0xff0000,
    point_label_color=0xff0000,
)

show_extended_anchor_overlay = True
if show_extended_anchor_overlay:
    plot_extended = add_fold_lines_to_plot(
        plot=plot_extended,
        points=X_Ib,
        fold_lines=extended_reference_result_num["normal_connectivity"],
        show_points=True,
        show_lines=True,
        show_point_labels=True,
        show_line_labels=False,
        show_arrows=False,
        show_normals=False,
        line_color=0x0000ff,
        point_color=0x0000ff,
        point_label_color=0x0000ff,
    )



# Select the extended interlocked quarter pair to display.
extended_interlock_relation = "ur"  # choose "ur" or "lr"
extended_pair_display_num = extended_slitted_quarter_pairs_num[extended_interlock_relation]
X_Ia_extended = extended_pair_display_num["X_Ia_extended"]
X_Ib_extended = extended_pair_display_num["X_Ib_extended"]
Ia_expanded = extended_pair_display_num["connectivity"]

plot_extended_pair = add_fold_lines_to_plot(
    points=X_Ia_extended,
    fold_lines=Ia_expanded,
    show_points=True,
    show_lines=True,
    show_point_labels=True,
    show_line_labels=False,
    show_arrows=False,
    show_normals=False,
    line_color=0xff0000,
    point_color=0xff0000,
    point_label_color=0xff0000,
)

plot_extended_pair = add_fold_lines_to_plot(
    plot=plot_extended_pair,
    points=X_Ib_extended,
    fold_lines=Ia_expanded,
    show_points=True,
    show_lines=True,
    show_point_labels=True,
    show_line_labels=False,
    show_arrows=False,
    show_normals=False,
    line_color=0x0000ff,
    point_color=0x0000ff,
    point_label_color=0x0000ff,
)



def unit_facet_normal_from_upper_nodes(
    nodes,
    anchor_index,
    direction_index_1,
    direction_index_2,
    face_polygon_indices=None,
    eps=1e-12,
):
    first_direction = nodes[direction_index_1] - nodes[anchor_index]
    second_direction = nodes[direction_index_2] - nodes[anchor_index]
    normal_vector = np.cross(first_direction, second_direction)
    normal_length = float(np.linalg.norm(normal_vector))

    if normal_length < eps and face_polygon_indices is not None:
        polygon_points = np.asarray([nodes[int(index)] for index in face_polygon_indices], dtype=float)
        normal_vector = np.zeros(3, dtype=float)
        for i in range(len(polygon_points)):
            normal_vector += np.cross(polygon_points[i], polygon_points[(i + 1) % len(polygon_points)])
        normal_length = float(np.linalg.norm(normal_vector))

    if normal_length < eps:
        return None
    return normal_vector / normal_length


def facet_normal_and_thickness_from_global_z_height(
    nodes,
    anchor_index,
    direction_index_1,
    direction_index_2,
    face_polygon_indices=None,
):
    n_hat_f = unit_facet_normal_from_upper_nodes(
        nodes,
        anchor_index,
        direction_index_1,
        direction_index_2,
        face_polygon_indices=face_polygon_indices,
    )
    if n_hat_f is None:
        return None, None
    t_f = abs(float(np.dot(h_global_vector_num, n_hat_f)))
    return n_hat_f, t_f


def average_defined_facet_thickness(values):
    defined_values = [value for value in values if value is not None]
    if not defined_values:
        return None
    return sum(defined_values) / float(len(defined_values))


def first_defined_normal_vector(values):
    for value in values:
        if value is not None:
            return value
    return None


ur_extended_nodes_num = extended_slitted_quarter_pairs_num["ur"]["X_Ia_extended"]
lr_extended_nodes_num = extended_slitted_quarter_pairs_num["lr"]["X_Ia_extended"]

n_I_ur_num, t_I_ur_num = facet_normal_and_thickness_from_global_z_height(
    ur_extended_nodes_num,
    anchor_index=11,
    direction_index_1=14,
    direction_index_2=12,
    face_polygon_indices=[13, 24, 14, 11, 12],
)
n_I_lr_num, t_I_lr_num = facet_normal_and_thickness_from_global_z_height(
    lr_extended_nodes_num,
    anchor_index=11,
    direction_index_1=14,
    direction_index_2=12,
    face_polygon_indices=[13, 24, 14, 11, 12],
)

n_I_num = first_defined_normal_vector([n_I_lr_num, n_I_ur_num])
t_I_num = average_defined_facet_thickness([t_I_lr_num, t_I_ur_num])

n_II_num, t_II_num = facet_normal_and_thickness_from_global_z_height(
    lr_extended_nodes_num,
    anchor_index=11,
    direction_index_1=14,
    direction_index_2=15,
)
n_III_num, t_III_num = facet_normal_and_thickness_from_global_z_height(
    ur_extended_nodes_num,
    anchor_index=11,
    direction_index_1=14,
    direction_index_2=15,
)

facet_normal_vectors_num = {
    "n_I": n_I_num,
    "n_II": n_II_num,
    "n_III": n_III_num,
}
facets_thickness_num = {
    "t_I": t_I_num,
    "t_II": t_II_num,
    "t_III": t_III_num,
}

facets_thickness_num


# Tolerance distances in the same unit as the module geometry.
offset_tolerance_num = 0.05
slit_tolerance_num = 0.05

d_off_num = offset_tolerance_num
d_slit_num = slit_tolerance_num

if d_off_num < 0.0:
    raise ValueError("d_off must be non-negative.")
if d_slit_num < 0.0:
    raise ValueError("d_slit must be non-negative.")


def tolerance_direction_from_nodes(s_0, s_1, tolerance_distance, message, eps=1e-12):
    segment = np.asarray(s_1, dtype=float) - np.asarray(s_0, dtype=float)
    segment_length = float(np.linalg.norm(segment))
    if segment_length < eps:
        if tolerance_distance > 0.0:
            raise ValueError(message)
        return np.zeros(3, dtype=float), segment_length
    return segment / segment_length, segment_length


def offset_adjusted_node_17_from_contact_edge(X_Ib, eps=1e-12):
    s_0_off = np.asarray(X_Ib[1], dtype=float)
    s_1_off = np.asarray(X_Ib[0], dtype=float)
    u_hat_off, offset_segment_length = tolerance_direction_from_nodes(
        s_0_off,
        s_1_off,
        d_off_num,
        "cannot apply d_off from a nearly zero-length exterior offset segment.",
        eps=eps,
    )
    if d_off_num > offset_segment_length + eps:
        raise ValueError("d_off exceeds the selected exterior offset segment length.")
    return s_0_off + d_off_num * u_hat_off


def apply_d_slit_to_slit_opening(X_Ia_extended, eps=1e-12):
    X_shifted = X_Ia_extended.copy()

    outer_s_0 = X_Ia_extended[20]
    outer_s_1 = X_Ia_extended[16]
    inner_s_0 = X_Ia_extended[21]
    inner_s_1 = X_Ia_extended[19]

    u_hat_outer_slit, _ = tolerance_direction_from_nodes(
        outer_s_0,
        outer_s_1,
        d_slit_num,
        "cannot apply d_slit from a nearly zero-length outer slit segment.",
        eps=eps,
    )
    u_hat_inner_slit, _ = tolerance_direction_from_nodes(
        inner_s_0,
        inner_s_1,
        d_slit_num,
        "cannot apply d_slit from a nearly zero-length inner slit segment.",
        eps=eps,
    )

    outer_shift_vector = d_slit_num * u_hat_outer_slit
    inner_shift_vector = d_slit_num * u_hat_inner_slit

    for index in [20, 9]:
        X_shifted[index] = X_shifted[index] + outer_shift_vector
    for index in [19, 8]:
        X_shifted[index] = X_shifted[index] + inner_shift_vector

    return X_shifted


def build_tolerance_adjusted_extended_result(base_result, matched_node_18_length=None):
    X_Ia = base_result["X_Ia"]
    X_Ib = base_result["X_Ib"]
    X_Ia_extended = base_result["X_Ia_extended"].copy()

    X_Ia_extended[16] = X_Ib[0]
    X_Ia_extended[5] = X_Ia_extended[16] - h_global_vector_num
    X_Ia_extended[17] = offset_adjusted_node_17_from_contact_edge(X_Ib)
    X_Ia_extended[6] = X_Ia_extended[17] - h_global_vector_num

    if matched_node_18_length is None:
        X_Ia_extended[18] = build_node_18_from_compatible_ray(
            X_Ia,
            X_Ia_extended,
            X_Ib,
        )
    else:
        X_Ia_extended[18] = build_node_18_by_matching_segment_length(
            X_Ia,
            matched_node_18_length,
        )
    X_Ia_extended[7] = X_Ia_extended[18] - h_global_vector_num

    X_Ia_extended = apply_d_slit_to_slit_opening(X_Ia_extended)

    result = dict(base_result)
    result["X_Ia_extended"] = X_Ia_extended
    result["X_Ib_extended"] = base_result["X_Ib_extended"].copy()
    return result


tolerance_adjusted_quarter_pairs_work_num = {}
tolerance_adjusted_quarter_pairs_work_num[guiding_node_18_relation_num] = build_tolerance_adjusted_extended_result(
    extended_slitted_quarter_pairs_num[guiding_node_18_relation_num],
)
selected_toleranced_node_18_segment_length_num = np.linalg.norm(
    tolerance_adjusted_quarter_pairs_work_num[guiding_node_18_relation_num]["X_Ia_extended"][18]
    - tolerance_adjusted_quarter_pairs_work_num[guiding_node_18_relation_num]["X_Ia_extended"][15]
)
tolerance_adjusted_quarter_pairs_work_num[matched_node_18_relation_num] = build_tolerance_adjusted_extended_result(
    extended_slitted_quarter_pairs_num[matched_node_18_relation_num],
    matched_node_18_length=selected_toleranced_node_18_segment_length_num,
)

tolerance_adjusted_reference_quarter_pairs_num = {
    quarter_relation: tolerance_adjusted_quarter_pairs_work_num[quarter_relation]
    for quarter_relation in ["ur", "lr"]
}

tolerance_adjusted_interlock_relation = extended_interlock_relation  # choose "ur" or "lr"
tolerance_adjusted_result_num = tolerance_adjusted_reference_quarter_pairs_num[tolerance_adjusted_interlock_relation]
tolerance_adjusted_reference_num = tolerance_adjusted_result_num["X_Ia_extended"]
compatible_counterpart_before_tolerance_num = extended_slitted_quarter_pairs_num[tolerance_adjusted_interlock_relation]["X_Ib_extended"]
tolerance_adjusted_connectivity_num = tolerance_adjusted_result_num["connectivity"]

plot_tolerance_adjusted_reference = add_fold_lines_to_plot(
    points=tolerance_adjusted_reference_num,
    fold_lines=tolerance_adjusted_connectivity_num,
    show_points=True,
    show_lines=True,
    show_point_labels=True,
    show_line_labels=False,
    show_arrows=False,
    show_normals=False,
    line_color=0xff0000,
    point_color=0xff0000,
    point_label_color=0xff0000,
)

plot_tolerance_adjusted_reference = add_fold_lines_to_plot(
    plot=plot_tolerance_adjusted_reference,
    points=compatible_counterpart_before_tolerance_num,
    fold_lines=tolerance_adjusted_connectivity_num,
    show_points=True,
    show_lines=True,
    show_point_labels=True,
    show_line_labels=False,
    show_arrows=False,
    show_normals=False,
    line_color=0x0000ff,
    point_color=0x0000ff,
    point_label_color=0x0000ff,
)



def rebuild_compatible_pair_from_tolerance_adjusted_reference(tolerance_adjusted_result):
    quarter_relation = tolerance_adjusted_result["quarter_relation"]
    result = dict(tolerance_adjusted_result)
    result["X_Ib_extended"] = compatible_placement(
        tolerance_adjusted_result["X_Ia_extended"],
        quarter_relation,
    )
    return result


tolerance_adjusted_extended_quarter_pairs_num = {
    quarter_relation: rebuild_compatible_pair_from_tolerance_adjusted_reference(
        tolerance_adjusted_reference_quarter_pairs_num[quarter_relation]
    )
    for quarter_relation in ["ur", "lr"]
}

extended_slitted_quarter_pairs_for_full_module_num = tolerance_adjusted_extended_quarter_pairs_num

tolerance_adjusted_display_relation = tolerance_adjusted_interlock_relation  # choose "ur" or "lr"
tolerance_adjusted_pair_display_num = tolerance_adjusted_extended_quarter_pairs_num[tolerance_adjusted_display_relation]
X_Ia_tolerance_adjusted_extended = tolerance_adjusted_pair_display_num["X_Ia_extended"]
X_Ib_tolerance_adjusted_extended = tolerance_adjusted_pair_display_num["X_Ib_extended"]
Ia_tolerance_adjusted_expanded = tolerance_adjusted_pair_display_num["connectivity"]

plot_tolerance_adjusted_pair = add_fold_lines_to_plot(
    points=X_Ia_tolerance_adjusted_extended,
    fold_lines=Ia_tolerance_adjusted_expanded,
    show_points=True,
    show_lines=True,
    show_point_labels=True,
    show_line_labels=False,
    show_arrows=False,
    show_normals=False,
    line_color=0xff0000,
    point_color=0xff0000,
    point_label_color=0xff0000,
)

plot_tolerance_adjusted_pair = add_fold_lines_to_plot(
    plot=plot_tolerance_adjusted_pair,
    points=X_Ib_tolerance_adjusted_extended,
    fold_lines=Ia_tolerance_adjusted_expanded,
    show_points=True,
    show_lines=True,
    show_point_labels=True,
    show_line_labels=False,
    show_arrows=False,
    show_normals=False,
    line_color=0x0000ff,
    point_color=0x0000ff,
    point_label_color=0x0000ff,
)



extended_slitted_quarter_pairs_for_full_module_num = globals().get(
    "extended_slitted_quarter_pairs_for_full_module_num",
    extended_slitted_quarter_pairs_num,
)
extended_vertical_connections_definition = np.vstack([
    vertical_connections_slit_definition,
    np.array([[23, 24]], dtype=np.uint32),
]).astype(np.uint32)


def extended_module_quarter_from_result(extended_result):
    return {
        "nodes": extended_result["X_Ia_extended"].copy(),
        "connectivity": extended_result["connectivity"].copy(),
        "n_lower": 11,
        "vertical_connections": extended_vertical_connections_definition.copy(),
    }


extended_slitted_module_quarters_num = {
    quarter_relation: extended_module_quarter_from_result(
        extended_slitted_quarter_pairs_for_full_module_num[quarter_relation]
    )
    for quarter_relation in ["ur", "lr"]
}


def rotate_extended_slitted_module_quarter_z_pi(extended_module_quarter):
    return {
        "nodes": rotate_nodes_z_pi(extended_module_quarter["nodes"]),
        "connectivity": extended_module_quarter["connectivity"].copy(),
        "n_lower": extended_module_quarter["n_lower"],
        "vertical_connections": extended_module_quarter["vertical_connections"].copy(),
    }


def build_full_extended_slitted_module(extended_quarters):
    M_ur = extended_quarters["ur"]
    M_lr = extended_quarters["lr"]
    M_ll = rotate_extended_slitted_module_quarter_z_pi(M_ur)
    M_ul = rotate_extended_slitted_module_quarter_z_pi(M_lr)

    return {
        "ur": M_ur,
        "lr": M_lr,
        "ll": M_ll,
        "ul": M_ul,
    }


extended_module_wireframe_segments_to_hide = []
extended_module_wireframe_segments_to_add = []


def local_display_connectivity(connectivity, quarter_relation, segments_to_hide):
    hide_set = {
        tuple(sorted((int(i), int(j))))
        for q1, i, q2, j in segments_to_hide
        if q1 == quarter_relation and q2 == quarter_relation
    }
    kept = []
    for i, j in np.asarray(connectivity, dtype=np.uint32):
        if tuple(sorted((int(i), int(j)))) not in hide_set:
            kept.append([int(i), int(j)])
    return np.asarray(kept, dtype=np.uint32)


def plot_full_extended_slitted_module(full_module, show_point_labels=False):
    colors = {
        "ur": 0x111111,
        "lr": 0x444444,
        "ll": 0x111111,
        "ul": 0x444444,
    }
    plot = k3d.plot(grid_visible=True)

    for quarter_relation in ["ur", "lr", "ll", "ul"]:
        nodes = full_module[quarter_relation]["nodes"].astype(np.float32)
        connectivity = local_display_connectivity(
            full_module[quarter_relation]["connectivity"],
            quarter_relation,
            extended_module_wireframe_segments_to_hide,
        )

        for i, j in connectivity:
            plot += k3d.line(
                np.vstack([nodes[i], nodes[j]]).astype(np.float32),
                color=colors[quarter_relation],
                width=0.007,
            )

        plot += k3d.points(nodes, color=colors[quarter_relation], point_size=0.018)

        if show_point_labels:
            for index, point in enumerate(nodes):
                plot += k3d.text(
                    format_node_label(index),
                    position=point.astype(np.float32),
                    color=colors[quarter_relation],
                    size=0.50,
                )

    for q1, i, q2, j in extended_module_wireframe_segments_to_add:
        p1 = full_module[q1]["nodes"][i].astype(np.float32)
        p2 = full_module[q2]["nodes"][j].astype(np.float32)
        plot += k3d.line(
            np.vstack([p1, p2]).astype(np.float32),
            color=0x0066cc,
            width=0.010,
        )

    return plot


full_extended_slitted_module_num = build_full_extended_slitted_module(extended_slitted_module_quarters_num)

plot_full_extended_slitted = plot_full_extended_slitted_module(
    full_extended_slitted_module_num,
    show_point_labels=True,
)


def module_reference_node(quarter_relation, local_index):
    return np.asarray(full_extended_slitted_module_num[quarter_relation]["nodes"][int(local_index)], dtype=float)


def midpoint_between_reference_nodes(node_a, node_b):
    quarter_a, local_index_a = node_a
    quarter_b, local_index_b = node_b
    return 0.5 * (
        module_reference_node(quarter_a, local_index_a)
        + module_reference_node(quarter_b, local_index_b)
    )


def xy_projected_distance(point_a, point_b):
    point_a = np.asarray(point_a, dtype=float)
    point_b = np.asarray(point_b, dtype=float)
    return float(np.linalg.norm(point_b[:2] - point_a[:2]))


def z_projected_distance(point_a, point_b):
    point_a = np.asarray(point_a, dtype=float)
    point_b = np.asarray(point_b, dtype=float)
    return abs(float(point_b[2] - point_a[2]))


module_width_start_num = midpoint_between_reference_nodes(("ll", 7), ("ul", 7))
module_width_end_num = midpoint_between_reference_nodes(("ur", 7), ("lr", 7))
module_depth_start_num = module_reference_node("ll", 2)
module_depth_end_num = module_reference_node("ul", 2)
module_height_start_num = midpoint_between_reference_nodes(("ur", 0), ("lr", 0))
module_height_end_num = midpoint_between_reference_nodes(("ur", 15), ("lr", 15))

module_reference_dimensions_num = {
    "L_x": xy_projected_distance(module_width_start_num, module_width_end_num),
    "L_y": xy_projected_distance(module_depth_start_num, module_depth_end_num),
    "L_z": z_projected_distance(module_height_start_num, module_height_end_num),
}

module_reference_dimensions_num


# Circular-section dimensions for the hole, bolt, and membrane geometry.
d_shank_num = 0.12
d_head_num = 0.24
h_head_num = 0.08
t_mem_num = 0.025

r_shank_num = 0.5 * d_shank_num
r_head_num = 0.5 * d_head_num
r_hole_num = r_shank_num + t_mem_num
d_hole_num = 2.0 * r_hole_num


def make_circle_plane_frame(normal, preferred_axis=None):
    normal = unit_vector(normal)
    if preferred_axis is None:
        preferred_axis = np.array([1.0, 0.0, 0.0], dtype=float)
        if abs(np.dot(normal, unit_vector(preferred_axis))) > 0.9:
            preferred_axis = np.array([0.0, 1.0, 0.0], dtype=float)

    r_hat = np.asarray(preferred_axis, dtype=float)
    r_hat = r_hat - np.dot(r_hat, normal) * normal
    if np.linalg.norm(r_hat) < 1e-12:
        r_hat = np.array([0.0, 1.0, 0.0], dtype=float)
        r_hat = r_hat - np.dot(r_hat, normal) * normal
    r_hat = unit_vector(r_hat)
    t_hat = unit_vector(np.cross(normal, r_hat))
    return r_hat, t_hat


def circle_points_at_center(center, normal, radius, n_circle=72, preferred_axis=None):
    center = np.asarray(center, dtype=float)
    r_hat, t_hat = make_circle_plane_frame(normal, preferred_axis=preferred_axis)
    angles = np.linspace(0.0, 2.0 * np.pi, n_circle, endpoint=True)
    return np.asarray([
        center + radius * (np.cos(angle) * r_hat + np.sin(angle) * t_hat)
        for angle in angles
    ], dtype=float)


def bolt_circle_set_at_center(center, normal, preferred_axis=None, n_circle=72):
    return {
        "shank": circle_points_at_center(center, normal, r_shank_num, n_circle, preferred_axis),
        "hole": circle_points_at_center(center, normal, r_hole_num, n_circle, preferred_axis),
        "head": circle_points_at_center(center, normal, r_head_num, n_circle, preferred_axis),
    }


def clean_module_face_polygon_loop(polygon):
    cleaned = []
    for item in polygon:
        if not cleaned or cleaned[-1] != item:
            cleaned.append(int(item))
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def module_quarter_surface_polygons_for_holes():
    return {
        "upper": [
            [13, 12, 11, 14, 24],
            [14, 11, 15],
            [14, 15, 16, 20, 19, 21, 22],
            [24, 14, 22, 25],
            [15, 18, 17, 16],
        ],
        "lower": [
            [2, 23, 3, 0, 1],
            [3, 0, 4, 10, 21, 22],
            [4, 10, 8, 9, 5],
            [5, 6, 7, 4],
        ],
        "side": [
            [18, 7, 6, 17],
            [17, 6, 5, 16],
            [16, 5, 9, 20],
            [20, 9, 8, 19],
            [19, 8, 10, 21],
            [22, 3, 23, 25],
            [25, 23, 24],
            [24, 23, 2, 13],
        ],
    }


def build_module_face_numbering_layer(full_module, quarter_order=("ur", "lr", "ll", "ul")):
    local_polygons = module_quarter_surface_polygons_for_holes()
    nodes = []
    faces = []
    face_data = []
    local_to_global = {}
    quarter_offsets = {}

    for quarter_relation in quarter_order:
        quarter_nodes = np.asarray(full_module[quarter_relation]["nodes"], dtype=float)
        offset = len(nodes)
        quarter_offsets[quarter_relation] = offset
        local_to_global[quarter_relation] = {}
        for local_index, point in enumerate(quarter_nodes):
            global_index = offset + int(local_index)
            local_to_global[quarter_relation][int(local_index)] = global_index
            nodes.append(point.copy())

    for quarter_relation in quarter_order:
        for surface_name in ["upper", "lower", "side"]:
            for local_polygon_index, polygon in enumerate(local_polygons[surface_name]):
                local_polygon = clean_module_face_polygon_loop(polygon)
                global_polygon = [
                    local_to_global[quarter_relation][local_index]
                    for local_index in local_polygon
                ]
                faces.append(global_polygon)
                face_data.append({
                    "face_id": len(faces) - 1,
                    "quarter": quarter_relation,
                    "surface": surface_name,
                    "local_polygon_index": local_polygon_index,
                    "local_polygon": local_polygon,
                    "global_polygon": global_polygon,
                    "quarter_offset": quarter_offsets[quarter_relation],
                })

    return {
        "nodes": np.asarray(nodes, dtype=float),
        "faces": faces,
        "face_data": face_data,
        "quarter_order": quarter_order,
        "quarter_offsets": quarter_offsets,
        "local_to_global": local_to_global,
    }


def global_module_face_node(quarter_relation, local_index):
    return int(module_face_numbering_layer_num["local_to_global"][quarter_relation][int(local_index)])


def plot_module_face_numbering_layer(numbering_layer, show_node_labels=True, show_face_labels=True):
    plot = k3d.plot(grid_visible=True)
    nodes = np.asarray(numbering_layer["nodes"], dtype=np.float32)
    faces = numbering_layer["faces"]

    for face_id, face in enumerate(faces):
        polygon = clean_module_face_polygon_loop(face)
        for i in range(len(polygon)):
            a = nodes[polygon[i]]
            b = nodes[polygon[(i + 1) % len(polygon)]]
            plot += k3d.line(np.asarray([a, b], dtype=np.float32), color=0x555555, width=0.006)
        if show_face_labels:
            center = np.mean(nodes[polygon], axis=0)
            plot += k3d.text(str(face_id), position=center.astype(np.float32), color=0x0055cc, size=0.45, label_box=True)

    if show_node_labels:
        for node_id, node in enumerate(nodes):
            plot += k3d.text(str(node_id), position=node.astype(np.float32), color=0xcc0000, size=0.45, label_box=True)

    return plot


module_face_numbering_layer_num = build_module_face_numbering_layer(full_extended_slitted_module_num)
module_face_nodes_num = module_face_numbering_layer_num["nodes"]
module_faces_num = module_face_numbering_layer_num["faces"]
module_face_data_num = module_face_numbering_layer_num["face_data"]

plot_module_face_numbering = plot_module_face_numbering_layer(
    module_face_numbering_layer_num,
    show_node_labels=True,
    show_face_labels=True,
)


def face_points(nodes, faces, face_id):
    return np.asarray([nodes[index] for index in faces[int(face_id)]], dtype=float)


def polygon_normal(points, eps=1e-12):
    points = np.asarray(points, dtype=float)
    for i in range(1, len(points) - 1):
        normal = np.cross(points[i] - points[0], points[i + 1] - points[0])
        if np.linalg.norm(normal) > eps:
            return unit_vector(normal)
    raise ValueError("cannot compute normal for degenerate polygon")


def polygon_2d_frame(points, normal):
    points = np.asarray(points, dtype=float)
    normal = unit_vector(normal)
    origin = points[0]

    e1 = None
    for point in points[1:]:
        candidate = point - origin
        candidate = candidate - np.dot(candidate, normal) * normal
        if np.linalg.norm(candidate) > 1e-12:
            e1 = unit_vector(candidate)
            break
    if e1 is None:
        raise ValueError("cannot build a 2D frame for degenerate polygon")

    e2 = unit_vector(np.cross(normal, e1))
    return origin, e1, e2


def project_points_to_polygon_2d(points, origin, e1, e2):
    points = np.asarray(points, dtype=float)
    shifted = points - origin
    return np.column_stack([shifted @ e1, shifted @ e2])


def point_in_polygon_2d(point, polygon, eps=1e-10):
    point = np.asarray(point, dtype=float)
    polygon = np.asarray(polygon, dtype=float)
    inside = False
    n = len(polygon)

    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]

        edge = b - a
        to_point = point - a
        cross = edge[0] * to_point[1] - edge[1] * to_point[0]
        dot = np.dot(to_point, edge)
        edge_len_sq = np.dot(edge, edge)
        if abs(cross) <= eps and dot >= -eps and dot <= edge_len_sq + eps:
            return True

        intersects = ((a[1] > point[1]) != (b[1] > point[1]))
        if intersects:
            x_intersection = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x_intersection >= point[0] - eps:
                inside = not inside

    return inside


def point_in_polygon_3d(point, polygon_points, normal):
    origin, e1, e2 = polygon_2d_frame(polygon_points, normal)
    polygon_2d = project_points_to_polygon_2d(polygon_points, origin, e1, e2)
    point_2d = project_points_to_polygon_2d(np.asarray([point], dtype=float), origin, e1, e2)[0]
    return point_in_polygon_2d(point_2d, polygon_2d)


def choose_interior_bisector_center(ref_point, polygon_points, normal, b_unit, distance_along_bisector):
    # v1+v2 gives one of the two possible angle bisectors. For concave or
    # re-entrant corners, the point inside the polygon can lie on the opposite
    # bisector. Test both and keep the one inside the selected face.
    candidate_a = ref_point + distance_along_bisector * b_unit
    candidate_b = ref_point - distance_along_bisector * b_unit

    inside_a = point_in_polygon_3d(candidate_a, polygon_points, normal)
    inside_b = point_in_polygon_3d(candidate_b, polygon_points, normal)

    if inside_a and not inside_b:
        return candidate_a, b_unit
    if inside_b and not inside_a:
        return candidate_b, -b_unit

    centroid = np.mean(np.asarray(polygon_points, dtype=float), axis=0)
    if np.linalg.norm(candidate_a - centroid) <= np.linalg.norm(candidate_b - centroid):
        return candidate_a, b_unit
    return candidate_b, -b_unit

def validate_face_reference_node(faces, source_face, ref_node):
    """Ensure that the selected reference node belongs to the selected face."""
    source_face = int(source_face)
    ref_node = int(ref_node)
    numbered_face = [int(index) for index in faces[source_face]]
    if ref_node not in numbered_face:
        raise ValueError(
            "reference node {} is not in face {}: {}".format(
                ref_node, source_face, numbered_face
            )
        )
    return ref_node


def nonzero_neighbor_on_face(nodes, face, ref_position, ref_point, direction, eps=1e-10):
    # The face-numbering layer keeps separate labels for coincident local points.
    # The incident edge directions used for the hole center must still be spatially nonzero.
    face = [int(index) for index in face]
    for step in range(1, len(face)):
        candidate_index = face[(ref_position + direction * step) % len(face)]
        candidate_point = np.asarray(nodes[candidate_index], dtype=float)
        if np.linalg.norm(candidate_point - ref_point) > eps:
            return candidate_point, candidate_index

    raise ValueError(
        "face {} has no nonzero neighbor around reference node {}".format(
            face,
            face[ref_position],
        )
    )


def calculate_hole_circle_geometry(nodes, faces, source_face, ref_node, edge_distance, n_circle=72):
    source_face = int(source_face)
    ref_node = int(ref_node)
    face = [int(index) for index in faces[source_face]]
    ref_node = validate_face_reference_node(faces, source_face, ref_node)

    points = face_points(nodes, faces, source_face)
    i = face.index(ref_node)
    ref_point = np.asarray(nodes[ref_node], dtype=float)
    prev_point, prev_node = nonzero_neighbor_on_face(nodes, face, i, ref_point, direction=-1)
    next_point, next_node = nonzero_neighbor_on_face(nodes, face, i, ref_point, direction=1)

    v1_unit = unit_vector(prev_point - ref_point)
    v2_unit = unit_vector(next_point - ref_point)
    bisector = v1_unit + v2_unit
    if np.linalg.norm(bisector) < 1e-12:
        raise ValueError("incident edge vectors at node {} are opposite".format(ref_node))
    b_unit = unit_vector(bisector)

    angle = np.arccos(np.clip(np.dot(v1_unit, v2_unit), -1.0, 1.0))
    if abs(np.sin(angle / 2.0)) < 1e-12:
        raise ValueError("invalid angle at reference node {}".format(ref_node))
    distance_along_bisector = edge_distance / np.sin(angle / 2.0)

    normal = polygon_normal(points)
    center, b_unit = choose_interior_bisector_center(
        ref_point,
        points,
        normal,
        b_unit,
        distance_along_bisector,
    )
    circles = bolt_circle_set_at_center(center, normal, preferred_axis=b_unit, n_circle=n_circle)

    return {
        "source_face": source_face,
        "ref_node": ref_node,
        "face_nodes": face,
        "face_points": points,
        "ref_point": ref_point,
        "prev_node": prev_node,
        "next_node": next_node,
        "prev_point": prev_point,
        "next_point": next_point,
        "edge_distance": edge_distance,
        "center": center,
        "normal": normal,
        "bisector": b_unit,
        "angle": angle,
        "circles": circles,
    }


def project_hole_center_to_face(center, normal, nodes, faces, target_face):
    target_points = face_points(nodes, faces, target_face)
    target_normal = polygon_normal(target_points)
    denominator = float(np.dot(normal, target_normal))
    if abs(denominator) < 1e-10:
        return None
    t = float(np.dot(target_points[0] - center, target_normal) / denominator)
    projected_center = center + t * normal
    projection_axis = projected_center - center
    if np.linalg.norm(projection_axis) > 1e-12:
        projection_axis_unit = unit_vector(projection_axis)
        source_normal_alignment = abs(float(np.dot(projection_axis_unit, unit_vector(normal))))
        target_normal_alignment = abs(float(np.dot(projection_axis_unit, target_normal)))
    else:
        source_normal_alignment = 1.0
        target_normal_alignment = abs(float(np.dot(unit_vector(normal), target_normal)))
    return {
        "target_face": int(target_face),
        "target_points": target_points,
        "target_normal": target_normal,
        "distance": t,
        "source_normal_alignment": source_normal_alignment,
        "target_normal_alignment": target_normal_alignment,
        "center": projected_center,
        "circles": bolt_circle_set_at_center(projected_center, normal, preferred_axis=None),
    }


def map_outer_hole_to_counterpart_contact_face(hole_geometry, contact_relation, nodes, faces, contact_face):
    """Express the outer hole center on the counterpart contact face."""
    pairwise_placement_result = pairwise_placement_results_num[contact_relation]
    R = np.asarray(pairwise_placement_result["R"], dtype=float)
    T = np.asarray(pairwise_placement_result["T"], dtype=float)

    mapped_center = R.T @ (hole_geometry["center"] - T)
    mapped_normal = unit_vector(R.T @ hole_geometry["normal"])
    mapped_bisector = unit_vector(R.T @ hole_geometry["bisector"])

    contact_points = face_points(nodes, faces, contact_face)
    contact_normal = polygon_normal(contact_points)
    if np.dot(contact_normal, mapped_normal) < 0.0:
        contact_normal = -contact_normal

    contact_projection = project_hole_center_to_face(
        mapped_center,
        contact_normal,
        nodes,
        faces,
        contact_face,
    )
    contact_center = mapped_center if contact_projection is None else contact_projection["center"]

    return {
        "source_face": int(contact_face),
        "ref_node": None,
        "center": contact_center,
        "normal": contact_normal,
        "bisector": mapped_bisector,
        "circles": bolt_circle_set_at_center(contact_center, contact_normal, preferred_axis=mapped_bisector),
        "mapped_center_before_contact_projection": mapped_center,
        "contact_projection": contact_projection,
        "contact_relation": contact_relation,
    }


def build_standard_hole_results(nodes, faces, specs):
    results = []
    for index, spec in enumerate(specs):
        outer = calculate_hole_circle_geometry(
            nodes,
            faces,
            spec["source_face"],
            spec["ref_node"],
            spec.get("edge_distance", bolt_edge_distance_num),
        )
        outer_projection = project_hole_center_to_face(
            outer["center"],
            outer["normal"],
            nodes,
            faces,
            spec["outer_project_face"],
        )

        inner = map_outer_hole_to_counterpart_contact_face(
            outer,
            spec["contact_relation"],
            nodes,
            faces,
            spec["inner_contact_face"],
        )
        inner_projection = project_hole_center_to_face(
            inner["center"],
            inner["normal"],
            nodes,
            faces,
            spec["inner_project_face"],
        )

        results.append({
            "index": index,
            "label": spec.get("label", str(index)),
            "spec": spec,
            "outer": outer,
            "outer_projection": outer_projection,
            "inner": inner,
            "inner_projection": inner_projection,
        })
    return results


def plot_standard_hole_results(numbering_layer, hole_results, show_node_labels=False, show_face_labels=True):
    import k3d
    plot = plot_module_face_numbering_layer(numbering_layer, show_node_labels=show_node_labels, show_face_labels=show_face_labels)

    circle_colors = {
        "shank": 0x00aa00,
        "hole": 0xff00ff,
        "head": 0x00c8ff,
    }
    label_size = 0.32

    def add_family(prefix, geometry, projection, label, color):
        nonlocal plot
        plot += k3d.points(geometry["center"].reshape(1, 3).astype(np.float32), point_size=0.045, color=color)
        ref_point = geometry.get("ref_point", None)
        if ref_point is not None:
            ref_point = np.asarray(ref_point, dtype=float)
            plot += k3d.points(ref_point.reshape(1, 3).astype(np.float32), point_size=0.07, color=0x7a00cc)
            plot += k3d.line(np.asarray([ref_point, geometry["center"]], dtype=np.float32), color=0x7a00cc, width=0.01)
        plot += k3d.text(
            "{}{}".format(prefix, label),
            position=geometry["center"].astype(np.float32),
            color=color,
            size=label_size,
            label_box=True,
        )
        for circle_name, circle in geometry["circles"].items():
            plot += k3d.line(circle.astype(np.float32), color=circle_colors[circle_name], width=0.008)

        if projection is not None:
            plot += k3d.points(projection["center"].reshape(1, 3).astype(np.float32), point_size=0.045, color=0xff0000)
            plot += k3d.line(np.asarray([geometry["center"], projection["center"]], dtype=np.float32), color=0x0077ff, width=0.008)
            plot += k3d.text(
                "P{}{}".format(prefix, label),
                position=projection["center"].astype(np.float32),
                color=0xff0000,
                size=label_size,
                label_box=True,
            )
            for circle_name, circle in projection["circles"].items():
                plot += k3d.line(circle.astype(np.float32), color=circle_colors[circle_name], width=0.006)

    for result in hole_results:
        add_family("O", result["outer"], result["outer_projection"], result["label"], 0x0000ff)
        add_family("I", result["inner"], result["inner_projection"], result["label"], 0x7a00cc)

    return plot

# Positioning input for the center measured from the two incident edges at the reference node.
bolt_edge_distance_num = 0.35

# Outer holes follow the selected lower/upper finite-thickness faces.
# Reference nodes are written from the Section 21 face-numbering layer.

standard_hole_specs_num = [
    {
        "source_face": 5,
        "ref_node": global_module_face_node("ur", 23),
        "outer_project_face": 0,
        "contact_relation": "ur",
        "inner_contact_face": 38,
        "inner_project_face": 42,
        "edge_distance": bolt_edge_distance_num,
        "label": "0",
    },
    {
        "source_face": 4,
        "ref_node": global_module_face_node("ur", 17),
        "outer_project_face": 8,
        "contact_relation": "ur",
        "inner_contact_face": 39,
        "inner_project_face": 34,
        "edge_distance": bolt_edge_distance_num,
        "label": "1",
    },
    {
        "source_face": 21,
        "ref_node": global_module_face_node("lr", 17),
        "outer_project_face": 25,
        "contact_relation": "lr",
        "inner_contact_face": 56,
        "inner_project_face": 51,
        "edge_distance": bolt_edge_distance_num,
        "label": "2",
    },
    {
        "source_face": 22,
        "ref_node": global_module_face_node("lr", 23),
        "outer_project_face": 17,
        "contact_relation": "lr",
        "inner_contact_face": 55,
        "inner_project_face": 59,
        "edge_distance": bolt_edge_distance_num,
        "label": "3",
    },
    {
        "source_face": 39,
        "ref_node": global_module_face_node("ll", 23),
        "outer_project_face": 34,
        "contact_relation": "ll",
        "inner_contact_face": 4,
        "inner_project_face": 8,
        "edge_distance": bolt_edge_distance_num,
        "label": "4",
    },
    {
        "source_face": 38,
        "ref_node": global_module_face_node("ll", 17),
        "outer_project_face": 42,
        "contact_relation": "ll",
        "inner_contact_face": 5,
        "inner_project_face": 0,
        "edge_distance": bolt_edge_distance_num,
        "label": "5",
    },
    {
        "source_face": 55,
        "ref_node": global_module_face_node("ul", 17),
        "outer_project_face": 59,
        "contact_relation": "ul",
        "inner_contact_face": 22,
        "inner_project_face": 17,
        "edge_distance": bolt_edge_distance_num,
        "label": "6",
    },
    {
        "source_face": 56,
        "ref_node": global_module_face_node("ul", 23),
        "outer_project_face": 51,
        "contact_relation": "ul",
        "inner_contact_face": 21,
        "inner_project_face": 25,
        "edge_distance": bolt_edge_distance_num,
        "label": "7",
    },
]
standard_hole_results_num = build_standard_hole_results(
    module_face_nodes_num,
    module_faces_num,
    standard_hole_specs_num,
)

plot_standard_hole_boundaries = plot_standard_hole_results(
    module_face_numbering_layer_num,
    standard_hole_results_num,
    show_node_labels=True,
    show_face_labels=True,
)

# Shared names used by the following hole, mesh, and connector sections.
hole_specs_num = standard_hole_specs_num
hole_results_num = standard_hole_results_num
plot_hole_boundaries = plot_standard_hole_boundaries


def module_quarter_upper_to_lower_index(local_index):
    upper_to_lower = {
        11: 0,
        12: 1,
        13: 2,
        14: 3,
        15: 4,
        16: 5,
        17: 6,
        18: 7,
        19: 8,
        20: 9,
        21: 10,
        22: 3,
        23: 23,
        24: 23,
        25: 23,
    }
    return upper_to_lower[int(local_index)]


def clean_polygon_loop(polygon):
    cleaned = []
    for item in polygon:
        if not cleaned or cleaned[-1] != item:
            cleaned.append(item)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def local_extended_slitted_module_quarter_surface_polygons():
    # Surface polygons of one extended slitted quarter.
    upper_polygons = [
        [13, 12, 11, 14, 24],
        [14, 11, 15],
        [14, 15, 16, 20, 19, 21, 22],
        [24, 14, 22, 25],
        [15, 18, 17, 16],
    ]
    lower_polygons = [
        [2, 23, 3, 0, 1],
        [3, 0, 4, 10, 21, 22],
        [4, 10, 8, 9, 5],
        [5, 6, 7, 4],
    ]
    side_polygons = [
        [18, 7, 6, 17],
        [17, 6, 5, 16],
        [16, 5, 9, 20],
        [20, 9, 8, 19],
        [19, 8, 10, 21],
        [22, 3, 23, 25],
        [25, 23, 24],
        [24, 23, 2, 13],
    ]
    return {
        "upper": upper_polygons,
        "lower": lower_polygons,
        "side": side_polygons,
    }


def polygon_projection_frame(points):
    points = np.asarray(points, dtype=float)
    center = points.mean(axis=0)
    centered = points - center

    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    return center, vh[0], vh[1]


def polygon_to_2d(polygon, nodes):
    points = np.asarray(nodes, dtype=float)[polygon]
    center, e1, e2 = polygon_projection_frame(points)
    shifted = points - center
    return np.column_stack([shifted @ e1, shifted @ e2])


def signed_area_2d(points_2d):
    x = points_2d[:, 0]
    y = points_2d[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))


def point_in_triangle_2d(point, triangle, eps=1e-10):
    a, b, c = triangle
    v0 = c - a
    v1 = b - a
    v2 = point - a

    den = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(den) < eps:
        return False

    u = (v2[0] * v1[1] - v1[0] * v2[1]) / den
    v = (v0[0] * v2[1] - v2[0] * v0[1]) / den
    return u >= -eps and v >= -eps and (u + v) <= 1 + eps


def triangulate_polygon_ear_clipping(polygon, nodes, eps=1e-10):
    polygon = clean_polygon_loop(polygon)
    if len(polygon) < 3:
        return []
    if len(polygon) == 3:
        return [polygon]

    points_2d = polygon_to_2d(polygon, nodes)

    # Ear clipping avoids drawing fan triangles across concave slit openings.
    if signed_area_2d(points_2d) < 0:
        polygon = polygon[::-1]
        points_2d = points_2d[::-1]

    remaining = list(range(len(polygon)))
    triangles = []
    guard = 0

    while len(remaining) > 3 and guard < 10 * len(polygon):
        guard += 1
        ear_found = False

        for position, current in enumerate(remaining):
            previous = remaining[position - 1]
            next_index = remaining[(position + 1) % len(remaining)]

            a = points_2d[previous]
            b = points_2d[current]
            c = points_2d[next_index]

            d1, d2 = b - a, c - b
            cross_z = d1[0] * d2[1] - d1[1] * d2[0]
            if cross_z <= eps:
                continue

            candidate_triangle = np.array([a, b, c], dtype=float)
            contains_other_point = False
            for candidate in remaining:
                if candidate in [previous, current, next_index]:
                    continue
                if point_in_triangle_2d(points_2d[candidate], candidate_triangle, eps=eps):
                    contains_other_point = True
                    break

            if contains_other_point:
                continue

            triangles.append([polygon[previous], polygon[current], polygon[next_index]])
            remaining.pop(position)
            ear_found = True
            break

        if not ear_found:
            # Fallback only for nearly degenerate polygons.
            return [[polygon[0], polygon[i], polygon[i + 1]] for i in range(1, len(polygon) - 1)]

    triangles.append([polygon[remaining[0]], polygon[remaining[1]], polygon[remaining[2]]])
    return triangles


def triangulate_local_polygons(polygons, nodes):
    return np.array([
        triangle
        for polygon in polygons
        for triangle in triangulate_polygon_ear_clipping(polygon, nodes)
    ], dtype=np.uint32)


def sanitize_circle_ring(circle, eps=1e-10):
    circle = np.asarray(circle, dtype=float)
    if len(circle) > 1 and np.linalg.norm(circle[0] - circle[-1]) <= eps:
        return circle[:-1]
    return circle


def module_face_id_for(quarter_relation, surface_name, local_polygon_index):
    for item in module_face_data_num:
        if (
            item["quarter"] == quarter_relation
            and item["surface"] == surface_name
            and int(item["local_polygon_index"]) == int(local_polygon_index)
        ):
            return int(item["face_id"])
    return None


def face_matches_local_quarter(face_id, quarter_relation, surface_name, local_polygon_index):
    if face_id is None:
        return False
    item = module_face_data_num[int(face_id)]
    return (
        item["quarter"] == quarter_relation
        and item["surface"] == surface_name
        and int(item["local_polygon_index"]) == int(local_polygon_index)
    )


def hole_entries_for_module_quarter_face(quarter_relation, surface_name, local_polygon_index, hole_results):
    entries = []
    if hole_results is None:
        return entries

    for result in hole_results:
        label = result["label"]
        for prefix, geometry_key, projection_key in [
            ("O", "outer", "outer_projection"),
            ("I", "inner", "inner_projection"),
        ]:
            geometry = result.get(geometry_key)
            if geometry is not None and face_matches_local_quarter(
                geometry.get("source_face"), quarter_relation, surface_name, local_polygon_index
            ):
                entries.append({
                    "key": (prefix, label, "source"),
                    "circle": geometry["circles"]["hole"],
                    "center": geometry["center"],
                })

            projection = result.get(projection_key)
            if projection is not None and face_matches_local_quarter(
                projection.get("target_face"), quarter_relation, surface_name, local_polygon_index
            ):
                entries.append({
                    "key": ("P" + prefix, label, "projection"),
                    "circle": projection["circles"]["hole"],
                    "center": projection["center"],
                })

    return entries


def local_point_in_polygon_2d(point, polygon, eps=1e-10):
    point = np.asarray(point, dtype=float)
    polygon = np.asarray(polygon, dtype=float)
    inside = False
    n = len(polygon)

    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]
        edge = b - a
        to_point = point - a
        cross = edge[0] * to_point[1] - edge[1] * to_point[0]
        dot = np.dot(to_point, edge)
        edge_len_sq = np.dot(edge, edge)
        if abs(cross) <= eps and dot >= -eps and dot <= edge_len_sq + eps:
            return True

        intersects = ((a[1] > point[1]) != (b[1] > point[1]))
        if intersects:
            x_intersection = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x_intersection >= point[0] - eps:
                inside = not inside

    return inside


def triangulate_polygon_with_circular_holes(polygon, hole_entries, nodes_list, get_circle_ring_indices):
    try:
        from scipy.spatial import Delaunay
    except ImportError as exc:
        raise ImportError(
            "Section 23 needs scipy.spatial.Delaunay to triangulate polygon faces with circular holes. "
            "Install scipy in this Jupyter environment or run the non-holed overlay version."
        ) from exc

    outer_indices = clean_polygon_loop(polygon)
    outer_points = np.asarray([nodes_list[index] for index in outer_indices], dtype=float)
    normal = polygon_normal(outer_points)
    origin, e1, e2 = polygon_2d_frame(outer_points, normal)

    all_indices = list(outer_indices)
    hole_rings = []
    for entry in hole_entries:
        ring_indices = get_circle_ring_indices(entry["key"], entry["circle"])
        hole_rings.append(ring_indices)
        all_indices.extend(ring_indices)

    all_points = np.asarray([nodes_list[index] for index in all_indices], dtype=float)
    points_2d = project_points_to_polygon_2d(all_points, origin, e1, e2)
    outer_2d = points_2d[:len(outer_indices)]

    hole_polygons_2d = []
    start = len(outer_indices)
    for ring_indices in hole_rings:
        stop = start + len(ring_indices)
        hole_polygons_2d.append(points_2d[start:stop])
        start = stop

    triangulation = Delaunay(points_2d)
    kept = []
    for simplex in triangulation.simplices:
        centroid = points_2d[simplex].mean(axis=0)
        if not local_point_in_polygon_2d(centroid, outer_2d):
            continue
        if any(local_point_in_polygon_2d(centroid, hole_2d) for hole_2d in hole_polygons_2d):
            continue
        kept.append([all_indices[int(index)] for index in simplex])

    if not kept:
        return np.empty((0, 3), dtype=np.uint32)
    return np.asarray(kept, dtype=np.uint32)


def hole_wall_pairs_for_quarter(quarter_relation, hole_results):
    pairs = []
    if hole_results is None:
        return pairs

    for result in hole_results:
        label = result["label"]
        for prefix, geometry_key, projection_key in [
            ("O", "outer", "outer_projection"),
            ("I", "inner", "inner_projection"),
        ]:
            geometry = result.get(geometry_key)
            projection = result.get(projection_key)
            if geometry is None or projection is None:
                continue
            if face_quarter(geometry["source_face"]) != quarter_relation:
                continue
            if face_quarter(projection["target_face"]) != quarter_relation:
                continue
            pairs.append({
                "source_key": (prefix, label, "source"),
                "source_circle": geometry["circles"]["hole"],
                "projection_key": ("P" + prefix, label, "projection"),
                "projection_circle": projection["circles"]["hole"],
            })

    return pairs


def reorder_ring_indices_to_match(source_indices, projection_indices, nodes):
    source_indices = list(source_indices)
    projection_indices = list(projection_indices)
    source_points = np.asarray([nodes[index] for index in source_indices], dtype=float)
    projection_points = np.asarray([nodes[index] for index in projection_indices], dtype=float)

    source_center = source_points.mean(axis=0)
    projection_center = projection_points.mean(axis=0)
    source_vectors = source_points - source_center
    projection_vectors = projection_points - projection_center

    source_norms = np.linalg.norm(source_vectors, axis=1)
    projection_norms = np.linalg.norm(projection_vectors, axis=1)
    if np.any(source_norms < 1e-12) or np.any(projection_norms < 1e-12):
        raise ValueError("hole ring contains a point too close to its center")

    source_vectors = source_vectors / source_norms[:, None]
    projection_vectors = projection_vectors / projection_norms[:, None]

    best_indices = projection_indices
    best_error = None
    candidates = [
        (projection_vectors, projection_indices),
        (projection_vectors[::-1], projection_indices[::-1]),
    ]

    for candidate_vectors, candidate_indices in candidates:
        for shift in range(len(candidate_indices)):
            rolled_vectors = np.roll(candidate_vectors, -shift, axis=0)
            error = float(np.sum(np.linalg.norm(source_vectors - rolled_vectors, axis=1)))
            if best_error is None or error < best_error:
                best_error = error
                best_indices = candidate_indices[shift:] + candidate_indices[:shift]

    return best_indices


def build_circular_hole_wall_faces(source_indices, projection_indices, nodes):
    count = min(len(source_indices), len(projection_indices))
    source_indices = list(source_indices)[:count]
    projection_indices = reorder_ring_indices_to_match(source_indices, list(projection_indices)[:count], nodes)
    faces = []
    for i in range(count):
        j = (i + 1) % count
        a = source_indices[i]
        b = source_indices[j]
        c = projection_indices[j]
        d = projection_indices[i]
        faces.append([a, b, c])
        faces.append([a, c, d])
    return np.asarray(faces, dtype=np.uint32)

def build_individual_extended_slitted_module_quarter_surface_mesh(
    extended_module_quarter,
    quarter_relation=None,
    hole_results=None,
):
    nodes_list = [point.copy() for point in np.asarray(extended_module_quarter["nodes"], dtype=float)]
    polygons = local_extended_slitted_module_quarter_surface_polygons()
    circle_ring_cache = {}

    def get_circle_ring_indices(key, circle):
        if key in circle_ring_cache:
            return circle_ring_cache[key]

        ring = sanitize_circle_ring(circle)
        indices = []
        for point in ring:
            indices.append(len(nodes_list))
            nodes_list.append(np.asarray(point, dtype=float).copy())
        circle_ring_cache[key] = indices
        return indices

    def triangulate_surface_group(surface_name):
        faces = []
        for local_polygon_index, polygon in enumerate(polygons[surface_name]):
            hole_entries = []
            if quarter_relation is not None and surface_name in ["upper", "lower"]:
                hole_entries = hole_entries_for_module_quarter_face(
                    quarter_relation,
                    surface_name,
                    local_polygon_index,
                    hole_results,
                )

            if hole_entries:
                hole_faces = triangulate_polygon_with_circular_holes(
                    polygon,
                    hole_entries,
                    nodes_list,
                    get_circle_ring_indices,
                )
                faces.extend(hole_faces.tolist())
            else:
                faces.extend(triangulate_polygon_ear_clipping(polygon, np.asarray(nodes_list, dtype=float)))

        if not faces:
            return np.empty((0, 3), dtype=np.uint32)
        return np.asarray(faces, dtype=np.uint32)

    upper_faces = triangulate_surface_group("upper")
    lower_faces = triangulate_surface_group("lower")
    side_faces = triangulate_local_polygons(polygons["side"], np.asarray(nodes_list, dtype=float))

    hole_wall_faces = []
    if quarter_relation is not None:
        for pair in hole_wall_pairs_for_quarter(quarter_relation, hole_results):
            source_indices = get_circle_ring_indices(pair["source_key"], pair["source_circle"])
            projection_indices = get_circle_ring_indices(pair["projection_key"], pair["projection_circle"])
            hole_wall_faces.extend(build_circular_hole_wall_faces(source_indices, projection_indices, nodes_list).tolist())

    hole_wall_faces = np.asarray(hole_wall_faces, dtype=np.uint32) if hole_wall_faces else np.empty((0, 3), dtype=np.uint32)
    nodes = np.asarray(nodes_list, dtype=float)
    faces = np.vstack([upper_faces, lower_faces, side_faces, hole_wall_faces]).astype(np.uint32)
    return {
        "nodes": nodes,
        "n_lower": extended_module_quarter["n_lower"],
        "faces": faces,
        "upper_faces": upper_faces,
        "lower_faces": lower_faces,
        "side_faces": side_faces,
        "hole_wall_faces": hole_wall_faces,
        "polygons": polygons,
        "label_node_count": 26,
        "circle_ring_cache": circle_ring_cache,
    }

def plot_individual_extended_slitted_module_quarter_surface_mesh(
    surface_mesh,
    color=0xE85D5D,
    show_points=False,
    show_point_labels=False,
):
    nodes = surface_mesh["nodes"].astype(np.float32)
    faces = surface_mesh["faces"].astype(np.uint32)

    plot = k3d.plot(grid_visible=True)
    plot += k3d.mesh(nodes, faces, color=color, side="double")

    if show_points:
        plot += k3d.points(nodes, color=0x111111, point_size=0.018)

    if show_point_labels:
        label_node_count = surface_mesh.get("label_node_count", len(nodes))
        for index, point in enumerate(nodes[:label_node_count]):
            plot += k3d.text(
                format_node_label(index),
                position=point.astype(np.float32),
                color=0x111111,
                size=0.45,
            )

    return plot

def face_quarter(face_id):
    return module_face_data_num[int(face_id)]["quarter"]


def add_hole_circles_for_quarter_to_plot(plot, quarter_relation, hole_results, label_size=0.32):
    circle_colors = {
        "shank": 0x00aa00,
        "hole": 0xff00ff,
        "head": 0x00c8ff,
    }

    def add_geometry(prefix, label, geometry, projection, center_color):
        nonlocal plot
        if face_quarter(geometry["source_face"]) != quarter_relation:
            return

        plot += k3d.points(
            geometry["center"].reshape(1, 3).astype(np.float32),
            point_size=0.045,
            color=center_color,
        )
        plot += k3d.text(
            "{}{}".format(prefix, label),
            position=geometry["center"].astype(np.float32),
            color=center_color,
            size=label_size,
            label_box=True,
        )
        for circle_name, circle in geometry["circles"].items():
            plot += k3d.line(circle.astype(np.float32), color=circle_colors[circle_name], width=0.014)

        if projection is not None and face_quarter(projection["target_face"]) == quarter_relation:
            plot += k3d.points(
                projection["center"].reshape(1, 3).astype(np.float32),
                point_size=0.045,
                color=0xff0000,
            )
            plot += k3d.line(
                np.asarray([geometry["center"], projection["center"]], dtype=np.float32),
                color=0x0077ff,
                width=0.008,
            )
            plot += k3d.text(
                "P{}{}".format(prefix, label),
                position=projection["center"].astype(np.float32),
                color=0xff0000,
                size=label_size,
                label_box=True,
            )
            for circle_name, circle in projection["circles"].items():
                plot += k3d.line(circle.astype(np.float32), color=circle_colors[circle_name], width=0.012)

    for result in hole_results:
        add_geometry("O", result["label"], result["outer"], result["outer_projection"], 0x0000ff)
        add_geometry("I", result["label"], result["inner"], result["inner_projection"], 0x7a00cc)

    return plot

selected_extended_slitted_module_quarter_mesh = "ur"  # choose "ur", "lr", "ll", or "ul"
selected_extended_slitted_module_quarter_surface_mesh_num = build_individual_extended_slitted_module_quarter_surface_mesh(
    full_extended_slitted_module_num[selected_extended_slitted_module_quarter_mesh],
    quarter_relation=selected_extended_slitted_module_quarter_mesh,
    hole_results=hole_results_num,
)
plot_selected_extended_module_quarter_surface_mesh = plot_individual_extended_slitted_module_quarter_surface_mesh(
    selected_extended_slitted_module_quarter_surface_mesh_num,
    color=0xE85D5D if selected_extended_slitted_module_quarter_mesh in ["ur", "ll"] else 0x4F8FD9,
    show_points=False,
    show_point_labels=True,
)
add_hole_circles_for_quarter_to_plot(
    plot_selected_extended_module_quarter_surface_mesh,
    selected_extended_slitted_module_quarter_mesh,
    hole_results_num,
)


def stack_full_extended_slitted_module_nodes(full_module, quarter_order=("ur", "lr", "ll", "ul")):
    stacked_nodes = []
    offsets = {}
    offset = 0

    for quarter in quarter_order:
        nodes = np.asarray(full_module[quarter]["nodes"], dtype=float)
        stacked_nodes.append(nodes)
        offsets[quarter] = offset
        offset += nodes.shape[0]

    return np.vstack(stacked_nodes), offsets


def qnode(quarter, local_index):
    return (quarter, int(local_index))


def lower_surface_copy(polygons):
    return [
        clean_polygon_loop([
            (quarter, local_index if local_index < 11 else module_quarter_upper_to_lower_index(local_index))
            for quarter, local_index in polygon
        ])
        for polygon in polygons
    ]


def polygon_to_global_indices(polygon, offsets):
    return np.array([
        offsets[quarter] + local_index
        for quarter, local_index in polygon
    ], dtype=np.uint32)


def triangulate_global_polygon(global_polygon, nodes):
    return triangulate_polygon_ear_clipping(clean_polygon_loop(list(global_polygon)), nodes)


# Compact closing surfaces between extended module quarters.
def compact_extended_upper_surface_polygons():
    # Inter-half compact facets connect the spatial upper half (ul/ur) to the spatial lower half (ll/lr).
    return [
        [qnode("lr", 18), qnode("ur", 18), qnode("ur", 15), qnode("lr", 15)],
        [qnode("ll", 15), qnode("ul", 15), qnode("ul", 18), qnode("ll", 18)],
        [qnode("ul", 15), qnode("ul", 11), qnode("ll", 11), qnode("ll", 15)],
        [qnode("ul", 11), qnode("ur", 11), qnode("lr", 11), qnode("ll", 11)],
        [qnode("ur", 11), qnode("ur", 15), qnode("lr", 15), qnode("lr", 11)],
    ]


# Side closures for the exposed compact bridges.
def compact_extended_side_surface_polygons():
    return [
        [qnode("ul", 18), qnode("ll", 18), qnode("ll", 7), qnode("ul", 7)],
        [qnode("lr", 18), qnode("ur", 18), qnode("ur", 7), qnode("lr", 7)],
    ]


def build_compact_full_extended_module_surface_mesh(full_module):
    nodes, offsets = stack_full_extended_slitted_module_nodes(full_module)

    upper_polygons = compact_extended_upper_surface_polygons()
    lower_polygons = lower_surface_copy(upper_polygons)
    side_polygons = compact_extended_side_surface_polygons()
    polygons = upper_polygons + lower_polygons + side_polygons

    global_polygons = [
        polygon_to_global_indices(polygon, offsets)
        for polygon in polygons
    ]
    faces = np.array([
        triangle
        for polygon in global_polygons
        for triangle in triangulate_global_polygon(polygon, nodes)
    ], dtype=np.uint32)

    return {
        "nodes": nodes,
        "faces": faces,
        "upper_polygons": upper_polygons,
        "lower_polygons": lower_polygons,
        "side_polygons": side_polygons,
        "polygons": polygons,
    }


def build_full_extended_slitted_module_surface_mesh(full_module, hole_results=None):
    module_quarter_meshes = {
        quarter: build_individual_extended_slitted_module_quarter_surface_mesh(
            full_module[quarter],
            quarter_relation=quarter,
            hole_results=hole_results,
        )
        for quarter in ["ur", "lr", "ll", "ul"]
    }
    compact_mesh = build_compact_full_extended_module_surface_mesh(full_module)

    return {
        "module_quarters": module_quarter_meshes,
        "compact": compact_mesh,
    }


def plot_full_extended_slitted_module_surface_mesh(
    full_surface_mesh,
    side="double",
    show_points=False,
    show_point_labels=False,
    show_compact_labels=False,
):
    colors = {
        "ur": 0xE85D5D,
        "ll": 0xE85D5D,
        "ul": 0x4F8FD9,
        "lr": 0x4F8FD9,
    }
    compact_color = 0x8E44AD
    plot = k3d.plot(grid_visible=True)

    for quarter in ["ur", "lr", "ll", "ul"]:
        mesh = full_surface_mesh["module_quarters"][quarter]
        nodes = mesh["nodes"].astype(np.float32)
        plot += k3d.mesh(
            nodes,
            mesh["faces"].astype(np.uint32),
            color=colors[quarter],
            side=side,
        )

        if show_points:
            plot += k3d.points(nodes, color=colors[quarter], point_size=0.018)

        if show_point_labels:
            for index, point in enumerate(nodes):
                plot += k3d.text(
                    format_node_label(index),
                    position=point.astype(np.float32),
                    color=colors[quarter],
                    size=0.45,
                )

    compact_mesh = full_surface_mesh["compact"]
    compact_nodes = compact_mesh["nodes"].astype(np.float32)
    plot += k3d.mesh(
        compact_nodes,
        compact_mesh["faces"].astype(np.uint32),
        color=compact_color,
        side=side,
    )

    if show_compact_labels:
        for index, point in enumerate(compact_nodes):
            plot += k3d.text(
                f"compact_{index}",
                position=point.astype(np.float32),
                color=compact_color,
                size=0.40,
            )

    return plot


full_extended_slitted_module_surface_mesh_num = build_full_extended_slitted_module_surface_mesh(
    full_extended_slitted_module_num,
    hole_results=hole_results_num,
)
plot_full_extended_surface_mesh = plot_full_extended_slitted_module_surface_mesh(
    full_extended_slitted_module_surface_mesh_num,
    show_points=False,
    show_point_labels=False,
    show_compact_labels=False,
)


def full_extended_module_closure_segments():
    # Display-only inter-half closure lines, applied to lower and upper surfaces.
    # Local lower nodes are 0..10; local upper nodes are shifted by n_lower = 11.
    lower_segments = [
        ("ll", 7, "ul", 7),
        ("ll", 4, "ul", 4),
        ("ll", 0, "ul", 0),
        ("lr", 1, "ur", 1),
        ("lr", 0, "ur", 0),
        ("lr", 4, "ur", 4),
        ("lr", 7, "ur", 7),
    ]
    upper_shift = 11
    upper_segments = [
        (q1, i + upper_shift, q2, j + upper_shift)
        for q1, i, q2, j in lower_segments
    ]
    return lower_segments + upper_segments


def add_full_extended_module_frame_to_plot(plot, module_data, color, show_point_labels=False):
    for quarter in ["ur", "lr", "ll", "ul"]:
        nodes = module_data[quarter]["nodes"].astype(np.float32)
        connectivity = module_data[quarter]["connectivity"].astype(np.uint32)

        for i, j in connectivity:
            plot += k3d.line(
                np.vstack([nodes[i], nodes[j]]).astype(np.float32),
                color=color,
                width=0.006,
            )

        plot += k3d.points(nodes, color=color, point_size=0.014)

        if show_point_labels:
            for index, point in enumerate(nodes):
                plot += k3d.text(
                    format_node_label(index),
                    position=point.astype(np.float32),
                    color=color,
                    size=0.35,
                )

    # Cross-quarter closure links close the same-side upper and lower gaps.
    for q1, i, q2, j in full_extended_module_closure_segments():
        points = np.vstack([
            module_data[q1]["nodes"][i],
            module_data[q2]["nodes"][j],
        ]).astype(np.float32)
        plot += k3d.line(points, color=color, width=0.006)

    return plot


def plot_full_extended_module_frame(full_module, color=0xff0000, show_point_labels=False):
    plot = k3d.plot(grid_visible=True)
    add_full_extended_module_frame_to_plot(plot, full_module, color, show_point_labels)
    return plot


def add_hole_boundary_circles_to_plot(plot, hole_results, color=0xff0000, width=0.014):
    # Draw the circular module boundary used by each opening.
    for result in hole_results:
        for geometry_key, projection_key in [
            ("outer", "outer_projection"),
            ("inner", "inner_projection"),
        ]:
            geometry = result.get(geometry_key)
            if geometry is not None:
                plot += k3d.line(
                    geometry["circles"]["hole"].astype(np.float32),
                    color=color,
                    width=width,
                )

            projection = result.get(projection_key)
            if projection is not None:
                plot += k3d.line(
                    projection["circles"]["hole"].astype(np.float32),
                    color=color,
                    width=width,
                )

    return plot


# Plot two complete extended modules as line graphs: reference and attached copy.
def plot_full_extended_module_pair(reference_module, moving_module, show_point_labels=False):
    plot = k3d.plot(grid_visible=True)
    add_full_extended_module_frame_to_plot(plot, reference_module, 0xff0000, show_point_labels)
    add_full_extended_module_frame_to_plot(plot, moving_module, 0x0000ff, show_point_labels)
    return plot


plot_full_extended_frame_module = plot_full_extended_module_frame(
    full_extended_slitted_module_num,
    color=0xff0000,
    show_point_labels=True,
)
add_hole_boundary_circles_to_plot(
    plot_full_extended_frame_module,
    hole_results_num,
    color=0xff0000,
    width=0.014,
)


def bolt_axis_frame(axis):
    axis = unit_vector(axis)
    helper = np.array([1.0, 0.0, 0.0], dtype=float)
    if abs(np.dot(axis, helper)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0], dtype=float)
    u = unit_vector(np.cross(axis, helper))
    v = unit_vector(np.cross(axis, u))
    return axis, u, v


def build_bolt_mesh_between_centers(start_center, end_center, shank_radius, head_radius, head_height, n_circle=48):
    """Build one continuous head-shank-head bolt mesh along the connector axis."""
    start_center = np.asarray(start_center, dtype=float)
    end_center = np.asarray(end_center, dtype=float)
    axis_vector = end_center - start_center
    shank_length = np.linalg.norm(axis_vector)
    if shank_length < 1e-10:
        raise ValueError("cannot build bolt mesh for coincident projected centers")

    axis, u, v = bolt_axis_frame(axis_vector)
    # Axial rings describe the head-shank-head profile around the bolt axis.
    ring_specs = [
        (-head_height, head_radius),
        (0.0, head_radius),
        (0.0, shank_radius),
        (shank_length, shank_radius),
        (shank_length, head_radius),
        (shank_length + head_height, head_radius),
    ]

    vertices = []
    for distance_along_axis, radius in ring_specs:
        center = start_center + distance_along_axis * axis
        for t in np.linspace(0.0, 2.0 * np.pi, n_circle, endpoint=False):
            vertices.append(center + radius * (np.cos(t) * u + np.sin(t) * v))

    faces = []
    ring_count = len(ring_specs)
    for ring_index in range(ring_count - 1):
        a0 = ring_index * n_circle
        b0 = (ring_index + 1) * n_circle
        for i in range(n_circle):
            j = (i + 1) % n_circle
            faces.append([a0 + i, a0 + j, b0 + j])
            faces.append([a0 + i, b0 + j, b0 + i])

    # End caps close the continuous bolt geometry.
    start_cap_center_index = len(vertices)
    vertices.append(start_center - head_height * axis)
    end_cap_center_index = len(vertices)
    vertices.append(start_center + (shank_length + head_height) * axis)

    first_ring = 0
    last_ring = (ring_count - 1) * n_circle
    for i in range(n_circle):
        j = (i + 1) % n_circle
        faces.append([start_cap_center_index, first_ring + j, first_ring + i])
        faces.append([end_cap_center_index, last_ring + i, last_ring + j])

    return {
        "nodes": np.asarray(vertices, dtype=float),
        "faces": np.asarray(faces, dtype=np.uint32),
        "axis_length": shank_length,
    }


def build_membrane_tube_mesh_between_centers(start_center, end_center, inner_radius, outer_radius, n_circle=48):
    """Build the membrane as a hollow tube around the bolt shank axis."""
    start_center = np.asarray(start_center, dtype=float)
    end_center = np.asarray(end_center, dtype=float)
    axis_vector = end_center - start_center
    tube_length = np.linalg.norm(axis_vector)
    if tube_length < 1e-10:
        raise ValueError("cannot build membrane mesh for coincident projected centers")
    if outer_radius < inner_radius - 1e-10:
        raise ValueError("membrane outer radius must not be smaller than inner radius")
    if outer_radius <= inner_radius + 1e-10:
        return None

    axis, u, v = bolt_axis_frame(axis_vector)

    def ring(center, radius):
        return [
            center + radius * (np.cos(t) * u + np.sin(t) * v)
            for t in np.linspace(0.0, 2.0 * np.pi, n_circle, endpoint=False)
        ]

    rings = [
        ring(start_center, inner_radius),
        ring(start_center, outer_radius),
        ring(end_center, outer_radius),
        ring(end_center, inner_radius),
    ]
    vertices = [point for current_ring in rings for point in current_ring]

    faces = []

    def add_band(ring_a, ring_b, flip=False):
        a0 = ring_a * n_circle
        b0 = ring_b * n_circle
        for i in range(n_circle):
            j = (i + 1) % n_circle
            if flip:
                faces.append([a0 + i, b0 + j, a0 + j])
                faces.append([a0 + i, b0 + i, b0 + j])
            else:
                faces.append([a0 + i, a0 + j, b0 + j])
                faces.append([a0 + i, b0 + j, b0 + i])

    # Start annulus, outer wall, end annulus, inner wall.
    add_band(0, 1, flip=True)
    add_band(1, 2, flip=False)
    add_band(2, 3, flip=True)
    add_band(3, 0, flip=False)

    return {
        "nodes": np.asarray(vertices, dtype=float),
        "faces": np.asarray(faces, dtype=np.uint32),
        "axis_length": tube_length,
    }


def rectangular_prism_mesh(x0, x1, y0, y1, z0, z1):
    nodes = np.asarray([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=float)
    faces = np.asarray([
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1],
        [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3],
        [3, 7, 4], [3, 4, 0],
    ], dtype=np.uint32)
    return nodes, faces


def add_bolt_radius_guide_circles(plot, center, normal, n_circle=96):
    # Three construction circles drawn in the same plane:
    # green   = bolt shank radius
    # magenta = module hole / membrane outer radius
    # cyan    = bolt head radius
    center = np.asarray(center, dtype=float)
    normal = unit_vector(normal)
    circle_specs = [
        (r_shank_num, 0x00aa00, 0.009),
        (r_hole_num, 0xff00ff, 0.010),
        (r_head_num, 0x00c8ff, 0.009),
    ]
    for radius, color, width in circle_specs:
        circle = circle_points_at_center(center, normal, radius, n_circle)
        plot += k3d.line(circle.astype(np.float32), color=color, width=width)
    return plot

def plot_bolt_membrane_aligned_contact_pair():
    # Two aligned facets provide a simple contact setting for the connector geometry.
    h_contact_pair = float(h_num)
    plot = k3d.plot(grid_visible=True)

    lower_contact_nodes, lower_contact_faces = rectangular_prism_mesh(-0.9, 0.9, -0.55, 0.55, -h_contact_pair, 0.0)
    upper_contact_nodes, upper_contact_faces = rectangular_prism_mesh(-0.9, 0.9, -0.55, 0.55, 0.0, h_contact_pair)
    plot += k3d.mesh(lower_contact_nodes.astype(np.float32), lower_contact_faces, color=0xe85d5d, opacity=0.28, side="double")
    plot += k3d.mesh(upper_contact_nodes.astype(np.float32), upper_contact_faces, color=0x4f8fd9, opacity=0.28, side="double")

    # Contact-side center and opposite projected center for the lower facet.
    contact_center = np.array([0.0, 0.0, 0.0], dtype=float)
    opposite_projected_center = np.array([0.0, 0.0, -h_contact_pair], dtype=float)
    # Exterior opening center on the paired upper facet.
    paired_exterior_center = np.array([0.0, 0.0, h_contact_pair], dtype=float)
    bolt_start_center = opposite_projected_center
    bolt_end_center = paired_exterior_center

    bolt_mesh = build_bolt_mesh_between_centers(
        bolt_start_center,
        bolt_end_center,
        shank_radius=r_shank_num,
        head_radius=r_head_num,
        head_height=h_head_num,
        n_circle=64,
    )
    membrane_mesh = build_membrane_tube_mesh_between_centers(
        bolt_start_center,
        bolt_end_center,
        inner_radius=r_shank_num,
        outer_radius=r_hole_num,
        n_circle=64,
    )

    # Draw the membrane around the shank and the continuous bolt geometry.
    if membrane_mesh is not None:
        plot += k3d.mesh(membrane_mesh["nodes"].astype(np.float32), membrane_mesh["faces"], color=0x00aa88, opacity=0.40, side="double")
    plot += k3d.mesh(bolt_mesh["nodes"].astype(np.float32), bolt_mesh["faces"], color=0x555555, side="double")

    axis_normal = unit_vector(opposite_projected_center - contact_center)
    # Radius guide circles on the relevant opening planes.
    add_bolt_radius_guide_circles(plot, contact_center, axis_normal)
    add_bolt_radius_guide_circles(plot, opposite_projected_center, axis_normal)
    add_bolt_radius_guide_circles(plot, paired_exterior_center, axis_normal)

    plot += k3d.text("shank", position=np.array([1.05, -0.45, 0.10], dtype=np.float32), color=0x00aa00, size=0.30)
    plot += k3d.text("membrane / hole", position=np.array([1.05, -0.45, 0.00], dtype=np.float32), color=0xff00ff, size=0.30)
    plot += k3d.text("head", position=np.array([1.05, -0.45, -0.10], dtype=np.float32), color=0x00c8ff, size=0.30)
    return plot


plot_bolt_membrane_aligned_contact = plot_bolt_membrane_aligned_contact_pair()
