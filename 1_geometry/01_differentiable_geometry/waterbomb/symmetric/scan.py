"""
Scan-to-nominal comparison and reconstruction for a manufactured waterbomb
module — the as-built side of the digital-twin loop described in
future_work/proposals/p11_digital_twin.tex (H11.1): represent the as-built
geometry as the deviation of the generating parameters plus a low-order
surface residual, rather than storing the raw scan.

Pipeline (see 3D-Scans/WB2-LC3/scan_comparison.ipynb for the driver):

    export_nominal_mesh()      nominal kind/part mesh + polygon-facet map
    load_scan()                raw STL -> cleaned, cached point sample
    register_scan()            scanner frame -> nominal frame (coarse + ICP)
    deviation_field/_stats()   point-to-surface QA metrics
    fit_parameters()           Method 1 -- global parametric refit
    reconstruct_planar()       Method 2 -- per-facet plane refit (same topology)
    poisson_reconstruct()      Method 3 -- free-form cross-check (needs open3d)

Free functions, not a WaterbombModule mixin: everything here operates on
trimesh objects/arrays produced by a module instance, not on the instance's
own state.
"""
import json
import os

import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .module import WaterbombModule
from .plot import Plot

#: the 7 TMSEB generating parameters Method 1 (fit_parameters) can refit
PARAM_NAMES = ("a", "b", "c", "e_x", "e_y", "gamma", "h")

#: How the nearest point of a mesh is found (deviation_field, the ICP of the
#: floor rule, fit_parameters, hausdorff_distance, assign_points_to_facets).
#: "open3d": open3d's RaycastingScene names a triangle, and _refine_closest
#: then finds the exact nearest point in float64 among the triangles around it;
#: the same result as trimesh on 20 000 points near S_0 and S(p), much faster
#: on S_0 (3562 triangles, many slivers) (2026-11-23).
#: "trimesh": mesh.nearest.on_surface, the former path (exact, slow on S_0).
CLOSEST_POINTS = "open3d"


def closest_on_surface(mesh, points):
    """(closest points, distances, triangle ids) of `points` on `mesh`, by the
    method CLOSEST_POINTS names. Same return values as
    trimesh's mesh.nearest.on_surface."""
    points = np.asarray(points, dtype=float)
    if CLOSEST_POINTS == "trimesh":
        return mesh.nearest.on_surface(points)
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    vertices = o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32))
    triangles = o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32))
    scene.add_triangles(vertices, triangles)
    answer = scene.compute_closest_points(o3d.core.Tensor(points.astype(np.float32)))
    triangle_ids = answer["primitive_ids"].numpy().astype(np.int64)
    closest = np.empty_like(points)
    distance = np.empty(len(points))
    chunk = 100_000
    for start in range(0, len(points), chunk):
        part = slice(start, start + chunk)
        c, d, t = _refine_closest(mesh, points[part], triangle_ids[part])
        closest[part], distance[part], triangle_ids[part] = c, d, t
    return closest, distance, triangle_ids


def _refine_closest(mesh, points, triangle_ids, max_rounds=5):
    """Exact nearest points from open3d's triangle choice. open3d works in
    float32 and on sliver triangles sometimes names a neighbor of the nearest
    triangle (up to 0.12 mm off, measured on S(p) 2026-11-23). Every point is
    therefore projected in float64 onto every triangle that shares a vertex
    with its current triangle, the nearest is kept, and this is repeated until
    no point changes its triangle. On 20 000 points near S_0 and S(p) the
    result equals trimesh's exact nearest points (2026-11-23)."""
    triangles = np.asarray(mesh.triangles)
    faces = np.asarray(mesh.faces)
    vertex_faces = mesh.vertex_faces                         # (V, k), padded with -1
    box_lo = triangles.min(axis=1)                           # bounding box of every triangle
    box_hi = triangles.max(axis=1)
    with np.errstate(all="ignore"):                          # zero-area triangles give NaN, never kept
        closest = trimesh.triangles.closest_point(triangles[triangle_ids], points)
    distance = np.linalg.norm(points - closest, axis=1)
    distance[~np.isfinite(distance)] = np.inf
    for _ in range(max_rounds):
        # candidate pairs (point, triangle sharing a vertex with its triangle)
        candidates = vertex_faces[faces[triangle_ids]].reshape(len(points), -1)
        rows = np.repeat(np.arange(len(points)), candidates.shape[1])
        cand = candidates.ravel()
        valid = cand >= 0
        rows, cand = rows[valid], cand[valid]
        # keep the candidates whose bounding box is nearer than the current
        # nearest point: only they can hold a nearer point
        gap = np.maximum(box_lo[cand] - points[rows], 0.0)
        gap = np.maximum(gap, points[rows] - box_hi[cand])
        can_be_nearer = np.linalg.norm(gap, axis=1) < distance[rows]
        rows, cand = rows[can_be_nearer], cand[can_be_nearer]
        if len(rows) == 0:
            break
        with np.errstate(all="ignore"):
            c = trimesh.triangles.closest_point(triangles[cand], points[rows])
        d = np.linalg.norm(points[rows] - c, axis=1)
        d[~np.isfinite(d)] = np.inf
        # the nearest candidate of every point
        order = np.lexsort((d, rows))
        first = np.ones(len(order), dtype=bool)
        first[1:] = rows[order][1:] != rows[order][:-1]
        best = order[first]
        point_of_best = rows[best]
        better = d[best] < distance[point_of_best] - 1e-12
        if not better.any():
            break
        moved = point_of_best[better]
        distance[moved] = d[best][better]
        closest[moved] = c[best][better]
        triangle_ids[moved] = cand[best][better]
    return closest, distance, triangle_ids


def _triangulate_polygon_mesh(X, faces):
    """Global triangle array + per-triangle source-facet id from a
    (X, faces) polygon mesh, using the same Newell-normal / local-2D-
    projection / ear-clipping path as Plot.plot_surfaces, so it triangulates
    the catalogue's mirrored surfaces exactly the way the rest of the repo
    already visualises them. Returns (triangles (T,3) int64, tri_face_id
    (T,) int64 -- index into `faces`)."""
    X = np.asarray(X, dtype=float)
    tris, tri_face_id = [], []
    for face_idx, face in enumerate(faces):
        face = list(face)
        n = len(face)
        if n < 3:
            continue
        face_pts = X[face]

        nrm = np.zeros(3)
        for k in range(n):
            p1, p2 = face_pts[k], face_pts[(k + 1) % n]
            nrm += np.cross(p1, p2)
        nrm_len = np.linalg.norm(nrm)
        if nrm_len < 1e-10:
            continue
        nrm /= nrm_len

        e1 = face_pts[1] - face_pts[0]
        e1_len = np.linalg.norm(e1)
        if e1_len < 1e-10:
            continue
        u_ax = e1 / e1_len
        v_ax = np.cross(nrm, u_ax)

        origin = face_pts[0]
        pts2d = np.column_stack([
            face_pts @ u_ax - origin @ u_ax,
            face_pts @ v_ax - origin @ v_ax,
        ])

        for a, b, c in Plot._triangulate_face(pts2d):
            tris.append([face[a], face[b], face[c]])
            tri_face_id.append(face_idx)

    return (np.array(tris, dtype=np.int64).reshape(-1, 3),
            np.array(tri_face_id, dtype=np.int64))


def export_nominal_mesh(wb, kind="TMSEB", part=0, tol=1e-6):
    """Build the full nominal `kind` module mesh (mirrored per `part`,
    default 0 = entire module `E`) as a clean trimesh.Trimesh. Triangle
    order/count is preserved (no trimesh dedup pass) so `tri_face_id` stays
    valid for mapping scan points back to their source facet.

    Returns (mesh, X, faces, tri_face_id):
        mesh          trimesh.Trimesh, mm, module-centred frame
        X             (N, 3) float64 -- polygon-mesh vertices (pre-triangulation)
        faces         list of vertex-index loops (one per polygon facet)
        tri_face_id   (T,) int64 -- source facet index of mesh.faces[i]
    """
    X, faces = wb.catalogue_surfaces(kind=kind, part=part, tol=tol)
    tris, tri_face_id = _triangulate_polygon_mesh(X, faces)
    mesh = trimesh.Trimesh(vertices=X, faces=tris, process=False)
    orient_outward(mesh)
    return mesh, X, faces, tri_face_id


def orient_outward(mesh):
    """Consistent winding with every normal pointing out of the solid.

    The catalogue polygons are wound either way, and fix_normals only makes
    the winding consistent: on a mesh that is not watertight (the TMSEB solid
    is open at its slits) it leaves the global orientation as it finds it,
    which for this solid is inward. A negative enclosed volume is the test,
    so the signed deviation of deviation_field is positive outside the solid.
    Triangle order is kept, so a tri_face_id map stays valid."""
    trimesh.repair.fix_normals(mesh)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def build_nominal_mesh(kwargs, kind="TMSEB", part=0, slit_factor=0.5, tol=1e-6):
    """Construct a fresh WaterbombModule from `kwargs` (a=..., b=..., etc.),
    run the pipeline stage needed for `kind`, and export its mesh. The one
    parameters -> mesh path shared by the initial nominal build and every
    Method-1 (fit_parameters) objective evaluation, so a rebuild during
    fitting is byte-for-byte the same construction as the reference mesh.
    ~20 ms per call (measured), so a 7-parameter finite-difference Jacobian
    stays cheap even over many optimizer iterations."""
    wb = WaterbombModule(**kwargs)
    wb.zero_thickness_module()
    wb.thick_module()
    wb.compute_translation_vector()
    if kind in ("TMS", "TMSE", "TMSEB"):
        wb.thick_module_slits(factor=slit_factor)
    if kind in ("TMSE", "TMSEB"):
        wb.thick_module_slits_extended()
    if kind == "TMSEB":
        wb.thick_module_slits_extended_bolts()
    return export_nominal_mesh(wb, kind=kind, part=part, tol=tol)


# ── Stage 1 -- load and preprocess a raw scan ──────────────────────────────

def load_scan(path, n_samples=200_000, cache=True, seed=0, force_mesh=False):
    """Load a raw scan STL, make it connectivity-aware (STL stores each
    triangle's 3 vertices independently, so `merge_vertices` is required
    before watertightness/component checks mean anything), drop every
    connected component except the largest (scanner fixture/support debris
    -- logged, not silently discarded), and return a surface point sample.

    Caches the sample + the dropped-component report next to `path` so
    repeated runs skip reloading the multi-million-triangle STL. Pass
    `force_mesh=True` to always load and clean the actual mesh even when
    the point-sample cache is hit -- needed by `compute_thickness_field`,
    which ray-casts against real geometry, not a point cloud.

    Returns (mesh, points, info):
        mesh    cleaned (largest-component) trimesh.Trimesh, or None if
                served from cache and `force_mesh` is False
        points  (n_samples, 3) float64 surface sample, scanner's own frame
        info    dict -- component/drop counts, for the "nothing silently
                dropped" record
    """
    points_cache = f"{path}.sample{n_samples}.npy"
    info_cache = f"{path}.sample{n_samples}.json"
    if cache and not force_mesh and os.path.exists(points_cache) and os.path.exists(info_cache):
        points = np.load(points_cache)
        with open(info_cache) as f:
            info = json.load(f)
        return None, points, info

    mesh = trimesh.load(path, process=False)
    mesh.merge_vertices()
    bodies = sorted(mesh.split(only_watertight=False), key=lambda b: len(b.faces), reverse=True)
    main = bodies[0]
    dropped_faces = sum(len(b.faces) for b in bodies[1:])
    info = {
        "n_components": len(bodies),
        "main_faces": int(len(main.faces)),
        "dropped_components": len(bodies) - 1,
        "dropped_faces": int(dropped_faces),
        "dropped_fraction": float(dropped_faces / len(mesh.faces)),
        "dropped_face_counts": [int(len(b.faces)) for b in bodies[1:21]],
        "main_watertight": bool(main.is_watertight),
    }

    points = main.sample(n_samples, seed=seed)

    if cache:
        np.save(points_cache, points)
        with open(info_cache, "w") as f:
            json.dump(info, f, indent=2)

    return main, points, info


def remove_floor_plane(points, ransac_thresh=2.0, removal_margin=12.0,
                        n_sub=30_000, n_trials=4000, seed=0):
    """Detect and strip the scanning-floor plane the specimen rested on
    during capture -- rigidly touching the module, so it survives Stage 1's
    largest-connected-component cleanup as part of the same body, and (for
    M2-M4 of this campaign) is large enough to dominate whole-cloud PCA and
    even a naive RANSAC search for the small hub facets.

    RANSAC (on a subsample) finds the single most-supported plane -- for a
    module resting flat on an extensive floor, this is reliably the floor,
    not any individual module panel (all of which are smaller and, except
    the hub, tilted relative to it by the fold angle gamma). The plane is
    refined by total-least-squares on its inliers, then every point within
    `removal_margin` of the refined plane is cut from the FULL point set
    (not just the RANSAC subsample) -- the margin is intentionally more
    generous than `ransac_thresh` so floor-adjacent noise/shadow points
    go with it too.

    Returns (points_without_floor, info) -- info records what was removed,
    for the "nothing silently dropped" transparency record.
    """
    rng = np.random.default_rng(seed)
    sub = points[rng.choice(len(points), min(n_sub, len(points)), replace=False)]

    best_count, best_inliers = -1, None
    for _ in range(n_trials):
        i0, i1, i2 = rng.choice(len(sub), 3, replace=False)
        p0, p1, p2 = sub[i0], sub[i1], sub[i2]
        n = np.cross(p1 - p0, p2 - p0)
        n_len = np.linalg.norm(n)
        if n_len < 1e-9:
            continue
        n = n / n_len
        inl = np.abs((sub - p0) @ n) < ransac_thresh
        count = int(inl.sum())
        if count > best_count:
            best_count, best_inliers = count, inl

    inlier_pts = sub[best_inliers]
    centroid = inlier_pts.mean(axis=0)
    centered = inlier_pts - centroid
    cov = (centered.T @ centered) / len(centered)
    _, eigvecs = np.linalg.eigh(cov)
    normal = eigvecs[:, 0]

    dist_full = (points - centroid) @ normal
    # Tangency guard: a real capture floor is EXTERNAL -- essentially the
    # whole cloud lies on ONE side of it. If a substantial fraction sits
    # beyond the margin on BOTH sides, the fitted plane cuts through the
    # specimen (RANSAC grabbed a module panel -- e.g. a scan that contains
    # no floor at all) and stripping it would delete real surface, so
    # nothing is removed and the plane is flagged as not-a-floor.
    frac_pos = float(np.mean(dist_full > removal_margin))
    frac_neg = float(np.mean(dist_full < -removal_margin))
    minority_side_frac = min(frac_pos, frac_neg)
    floor_detected = minority_side_frac < 0.05
    if floor_detected:
        keep = np.abs(dist_full) > removal_margin
    else:
        keep = np.ones(len(points), dtype=bool)
    info = {
        "floor_centroid": centroid.tolist(), "floor_normal": normal.tolist(),
        "ransac_inlier_frac": float(best_count / len(sub)),
        "floor_detected": floor_detected,
        "minority_side_frac": minority_side_frac,
        "n_removed": int((~keep).sum()), "n_kept": int(keep.sum()),
        "removed_frac": float((~keep).sum() / len(points)),
    }
    return points[keep], info


def largest_component(mesh):
    """The largest connected component of `mesh` (paper Sec. 3.2): triangles
    that share an edge are neighbors, connected-component labeling splits the
    mesh, and the component with the most triangles is kept. Returns
    (component, n_components, triangle count of every other component)."""
    labels = trimesh.graph.connected_component_labels(
        mesh.face_adjacency, node_count=len(mesh.faces))
    counts = np.bincount(labels)
    largest = int(np.argmax(counts))
    component = mesh.copy()
    component.update_faces(labels == largest)
    component.remove_unreferenced_vertices()
    others = np.delete(counts, largest)
    others = np.sort(others)[::-1]
    return component, len(counts), others


def _tls_plane(points):
    """Total-least-squares plane of `points` (paper Sec. 3.2, eq. floor): it
    passes through their mean, and its unit normal is the eigenvector of
    their covariance with the smallest eigenvalue."""
    mean = points.mean(axis=0)
    centered = points - mean
    cov = (centered.T @ centered) / len(centered)
    _, eigvecs = np.linalg.eigh(cov)
    normal = eigvecs[:, 0]
    return mean, normal


def remove_floor_hull(mesh, d_F=2.0, max_fits=100, chunk=8):
    """Floor removal of the paper, Sec. 3.2, on a mesh whose debris is
    already removed (largest_component):

    1. convex hull (Quickhull, scipy) of the mesh vertices v_j;
    2. for every hull triangle f, the number of vertices within d_F of its
       plane, n_f . (c_f - v_j) < d_F; the floor triangle f_F has the most;
    3. starting from the plane of f_F, a total-least-squares plane is fitted
       to the vertices within d_F of the current plane, until this set of
       vertices no longer changes;
    4. every triangle whose centroid lies within d_F of the final plane is
       cut;
    5. the largest connected component is kept, which drops the floor pieces
       the cut separated from the module.

    Returns (cleaned mesh, info). info["floor_centroid"] is the mean of the
    vertices of the last fit and info["floor_normal"] the unit normal n_F,
    turned to point from the floor into the module."""
    from scipy.spatial import ConvexHull
    V = np.asarray(mesh.vertices, dtype=float)

    # 1. the convex hull; hull.equations rows are (n_f, e_f) with
    #    n_f . x + e_f <= 0 for every vertex and |n_f| = 1
    hull = ConvexHull(V)
    equations = hull.equations

    # 2. vertices within d_F of every hull plane (in chunks of planes, to keep
    #    the distance matrix small)
    counts = np.zeros(len(equations), dtype=np.int64)
    for start in range(0, len(equations), chunk):
        eq = equations[start:start + chunk]
        dist_inside = -(V @ eq[:, :3].T + eq[:, 3])       # n_f . (c_f - v_j) >= 0
        counts[start:start + chunk] = (dist_inside < d_F).sum(axis=0)
    f_F = int(np.argmax(counts))
    normal = equations[f_F, :3]
    point_on_plane = -equations[f_F, 3] * normal

    # 3. total least squares on the vertices within d_F, until they stop changing
    near = np.abs((V - point_on_plane) @ normal) < d_F
    n_fits = 0
    while n_fits < max_fits:
        centroid, normal = _tls_plane(V[near])
        n_fits += 1
        new_near = np.abs((V - centroid) @ normal) < d_F
        if np.array_equal(new_near, near):
            break
        near = new_near
    converged = bool(n_fits < max_fits)

    # the normal points from the floor into the module
    if np.mean((V - centroid) @ normal) < 0:
        normal = -normal

    # 4. cut every triangle whose centroid lies within d_F of the floor plane
    centers = mesh.triangles_center
    in_band = np.abs((centers - centroid) @ normal) < d_F
    cut = mesh.copy()
    cut.update_faces(~in_band)
    cut.remove_unreferenced_vertices()

    # 5. the largest connected component
    cleaned, n_pieces, _ = largest_component(cut)

    info = {
        "method": "hull",
        "d_F": float(d_F),
        "n_hull_faces": int(len(equations)),
        "floor_face": f_F,
        "floor_face_count": int(counts[f_F]),
        "n_fits": n_fits,
        "converged": converged,
        "floor_vertex_frac": float(near.mean()),
        "floor_centroid": centroid.tolist(),
        "floor_normal": normal.tolist(),
        "floor_detected": True,
        "n_faces_in_band": int(in_band.sum()),
        "n_pieces_after_cut": int(n_pieces),
        "removed_frac": float(1.0 - len(cleaned.faces) / len(mesh.faces)),
        "n_kept_faces": int(len(cleaned.faces)),
        "n_kept_vertices": int(len(cleaned.vertices)),
    }
    return cleaned, info


def clean_scan_mesh(path, d_F=2.0, cache_path=None):
    """Cleaning of a raw scan as the paper, Sec. 3.2: coincident vertices
    merged, the largest connected component kept (debris removed), then the
    floor removed by remove_floor_hull. The vertices of the returned mesh are
    the scan points.

    The cleaned mesh is stored at `cache_path` (.npz: vertices float32, as
    the STL stores them, faces int32, and the info as JSON) and read from
    there when it exists. Returns (mesh, scan_info, floor_info)."""
    if cache_path is not None and os.path.exists(cache_path):
        z = np.load(cache_path)
        mesh = trimesh.Trimesh(vertices=z["vertices"].astype(float),
                               faces=z["faces"].astype(np.int64), process=False)
        scan_info = json.loads(str(z["scan_info"]))
        floor_info = json.loads(str(z["floor_info"]))
        return mesh, scan_info, floor_info

    raw = trimesh.load(path, process=False)
    raw.merge_vertices()
    main, n_components, others = largest_component(raw)
    scan_info = {
        "n_components": int(n_components),
        "main_faces": int(len(main.faces)),
        "dropped_components": int(n_components - 1),
        "dropped_faces": int(others.sum()),
        "dropped_fraction": float(others.sum() / len(raw.faces)),
        "dropped_face_counts": [int(c) for c in others[:20]],
        "main_watertight": bool(main.is_watertight),
    }
    del raw
    mesh, floor_info = remove_floor_hull(main, d_F=d_F)

    if cache_path is not None:
        tmp = f"{cache_path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, vertices=np.asarray(mesh.vertices, dtype=np.float32),
                 faces=np.asarray(mesh.faces, dtype=np.int32),
                 scan_info=json.dumps(scan_info), floor_info=json.dumps(floor_info))
        os.replace(tmp, cache_path)
    return mesh, scan_info, floor_info


# ── Stage 2 -- registration into the nominal frame ─────────────────────────

def _pca_axes(points):
    """(centroid, axes) of a point cloud -- axes columns are unit
    eigenvectors of the point covariance, sorted by decreasing eigenvalue
    (largest-spread axis first). Uses point covariance, not a mass inertia
    tensor, so it stays valid for a non-watertight raw scan.

    The triad is right-handed, det(axes) = +1. eigh returns either
    handedness, and a left-handed triad on one side only makes every start
    pose nom_axes @ sign @ scan_axes.T of register_scan a reflection, which
    ICP keeps (only its increments are forced proper): the scan is then
    aligned as its mirror image, with the same RMS on the mirror-symmetric
    design (E03 d0 and E08 d0, 2026-11-09). The third axis is turned in that
    case; a right-handed triad is returned as eigh gave it."""
    centroid = points.mean(axis=0)
    centered = points - centroid
    cov = (centered.T @ centered) / len(centered)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    axes = eigvecs[:, order]
    if np.linalg.det(axes) < 0:
        axes[:, 2] = -axes[:, 2]
    return centroid, axes


def _sign_combinations():
    """The 4 diagonal +-1 matrices with determinant +1 -- the proper-
    rotation subgroup of the 8 axis sign flips. Resolves the PCA
    eigenvector sign ambiguity without ever introducing a spurious mirror
    (a real cast module can't be its own mirror image, even though the
    idealized nominal model is mirror-symmetric)."""
    return [
        np.diag([sx, sy, sz]).astype(float)
        for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)
        if sx * sy * sz == 1
    ]


def icp_to_mesh(points, mesh, initial, max_iterations, tol=1e-5):
    """ICP of the paper, Sec. 3.3 (eq. icp): every iteration projects the moved
    points onto `mesh` (closest_on_surface) and, with these projections held
    fixed, computes the rotation and translation of least E from a singular
    value decomposition (trimesh's procrustes, no reflection, no scale). It
    stops after `max_iterations` or when E/n decreases by less than `tol`
    (mm^2), as trimesh.registration.icp does.

    Returns (matrix (4,4), E/n at the returned pose, iterations done); E/n is
    the mean squared distance of the moved points from `mesh`, so
    sqrt(E/n) is RMS_ICP (eq. icp-rms)."""
    matrix = np.array(initial, dtype=float)
    moved = trimesh.transform_points(points, matrix)
    closest, distance, _ = closest_on_surface(mesh, moved)
    cost = float(np.mean(distance ** 2))
    n_done = 0
    for _ in range(max_iterations):
        # R, m of least E with the projections held fixed
        step, _, _ = trimesh.registration.procrustes(
            moved, closest, reflection=False, translation=True, scale=False)
        new_matrix = step @ matrix
        new_moved = trimesh.transform_points(points, new_matrix)
        # project the moved points again
        new_closest, new_distance, _ = closest_on_surface(mesh, new_moved)
        new_cost = float(np.mean(new_distance ** 2))
        n_done += 1
        if new_cost > cost:
            break                      # E does not decrease: keep the last pose
        decrease = cost - new_cost
        matrix, moved, closest, cost = new_matrix, new_moved, new_closest, new_cost
        if decrease < tol:
            break
    return matrix, cost, n_done


def floor_start_poses(points, mesh, floor_normal):
    """The two coarse placements of the paper, Sec. 3.3 (eq. start).

    Principal axes (eigenvectors of the covariance, decreasing eigenvalue)
    of the scan points, a_s1..a_s3, and of the vertices of `mesh` (S_0),
    a_01..a_03. Signs:
      a_01 points along +y, from the edge y = -L_y/2 of S_0 into the module;
      a_03 points along +z; a_02 = a_03 x a_01 (right-handed);
      a_s1 points from the floor into the module, a_s1 . n_F > 0;
      a_s3 is tried with both signs; a_s2 = a_s3 x a_s1 (right-handed).
    R = A_0 A_s^T and m = xbar_0 - R xbar_s for each sign of a_s3.

    Returns [(sign of a_s3, 4x4 start pose), ...], two entries."""
    scan_centroid, scan_axes = _pca_axes(points)
    s0_centroid, s0_axes = _pca_axes(np.asarray(mesh.vertices))

    a01 = s0_axes[:, 0] * np.sign(s0_axes[1, 0])
    a03 = s0_axes[:, 2] * np.sign(s0_axes[2, 2])
    a02 = np.cross(a03, a01)
    A0 = np.column_stack([a01, a02, a03])

    n_F = np.asarray(floor_normal, dtype=float)
    as1 = scan_axes[:, 0] * np.sign(scan_axes[:, 0] @ n_F)

    poses = []
    for sign in (1.0, -1.0):
        as3 = sign * scan_axes[:, 2]
        as2 = np.cross(as3, as1)
        As = np.column_stack([as1, as2, as3])
        R = A0 @ As.T
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = s0_centroid - R @ scan_centroid
        poses.append((sign, T))
    return poses


def register_scan(points, nominal_mesh, n_sub=20_000, n_icp_coarse=15,
                   n_icp_final=60, seed=0, coarse="floor", floor_normal=None):
    """Rigid alignment of the scan points onto `nominal_mesh` (S_0).

    coarse="floor" (default, the paper, Sec. 3.3): the two placements of
    floor_start_poses (the floor fixes the sign of a_s1, only the sign of
    a_s3 is tried), each refined by icp_to_mesh in at most `n_icp_coarse`
    iterations; the one with the smaller E is refined in at most
    `n_icp_final` more. ICP runs on `n_sub` random scan points. Needs
    `floor_normal`, n_F pointing from the floor into the module, in the
    frame of `points`. Candidates carry "sign" = the sign of a_s3 and
    "cost" = E/n of the short refinement.

    coarse="signs4": the former path, described below.

    Coarse (PCA axis correspondence) + fine (ICP) rigid registration of
    `points` (scan, arbitrary scanner frame) into `nominal_mesh`'s frame.
    Rigid only -- reflection and scale are explicitly disabled in every ICP
    call, since a real cast module can't be mirrored and scale is meant to
    be a separate diagnostic (see `register_scan_similarity`), not folded
    into the shape-deviation numbers.

    Coarse step: match the scan's PCA axes to the nominal mesh's PCA axes,
    trying all 4 proper-rotation sign combinations (the point-cloud
    analogue of trimesh's own inertia-based `registration.mesh_other`,
    robust to a non-watertight scan since it only uses point covariance).
    Each candidate gets a short ICP run; the lowest-cost one is refined
    further. All 4 candidate costs are returned as the registration-
    robustness record -- if they aren't well separated, the coarse
    alignment is ambiguous and the result shouldn't be trusted blindly.

    Returns (transform (4,4), aligned_points, icp_rms_mm, candidates) where
    `candidates` is [{"sign": [...], "cost": ...}, ...] for all 4 trials.
    """
    rng = np.random.default_rng(seed)
    sub = points[rng.choice(len(points), min(n_sub, len(points)), replace=False)]

    if coarse == "floor":
        if floor_normal is None:
            raise ValueError("register_scan(coarse='floor') needs the floor normal n_F "
                             "of the cleaning (floor_info['floor_normal'])")
        candidates = []
        for sign, T0 in floor_start_poses(points, nominal_mesh, floor_normal):
            matrix, cost, n_it = icp_to_mesh(sub, nominal_mesh, T0, n_icp_coarse)
            candidates.append({"sign": sign, "cost": cost, "matrix": matrix,
                               "iterations": n_it})
        best = min(candidates, key=lambda c: c["cost"])
        matrix_final, cost_final, _ = icp_to_mesh(sub, nominal_mesh, best["matrix"], n_icp_final)
        if np.linalg.det(matrix_final[:3, :3]) <= 0:
            raise ValueError("register_scan: the pose is a reflection")
        aligned_points = trimesh.transform_points(points, matrix_final)
        return matrix_final, aligned_points, float(np.sqrt(cost_final)), candidates
    if coarse != "signs4":
        raise ValueError(f"register_scan: unknown coarse alignment {coarse!r}")

    scan_centroid, scan_axes = _pca_axes(sub)
    nom_centroid, nom_axes = _pca_axes(nominal_mesh.vertices)

    candidates = []
    best = None
    for sign in _sign_combinations():
        R0 = nom_axes @ sign @ scan_axes.T
        T0 = np.eye(4)
        T0[:3, :3] = R0
        T0[:3, 3] = nom_centroid - R0 @ scan_centroid

        matrix, _, cost = trimesh.registration.icp(
            sub, nominal_mesh, initial=T0, max_iterations=n_icp_coarse,
            reflection=False, scale=False,
        )
        entry = {"sign": sign.diagonal().tolist(), "cost": float(cost), "matrix": matrix}
        candidates.append(entry)
        if best is None or cost < best["cost"]:
            best = entry

    matrix_final, _, cost_final = trimesh.registration.icp(
        sub, nominal_mesh, initial=best["matrix"], max_iterations=n_icp_final,
        reflection=False, scale=False,
    )
    # the start poses are proper (right-handed axes of _pca_axes) and ICP adds
    # proper increments only, so a reflection here is an error, never a result
    if np.linalg.det(matrix_final[:3, :3]) <= 0:
        raise ValueError("register_scan: the pose is a reflection, the scan would be "
                         "aligned as its mirror image")

    aligned_points = trimesh.transform_points(points, matrix_final)
    return matrix_final, aligned_points, float(np.sqrt(cost_final)), candidates


def hub_facet_extent(faces, X, tol=1e-6):
    """(centroid, sorted in-plane extent) of the nominal model's central
    z=0 hub -- the small flat facets bounded by e_x/e_y that stay in the
    xy-plane regardless of the fold angle gamma (unlike every other facet,
    which is planar but tilted). Used as the size template for
    `find_hub_plane`'s RANSAC search in the raw scan."""
    flat = [f for f in faces if np.allclose(X[np.asarray(f)][:, 2], 0.0, atol=tol)]
    pts = np.vstack([X[f] for f in flat])
    extent = (pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min())
    return pts.mean(axis=0), tuple(sorted(extent))


def _ransac_planes(points, n_planes=10, n_trials=3000, dist_thresh=0.8,
                    min_inliers=150, seed=0):
    """Sequential RANSAC: extract up to `n_planes` dominant planes from
    `points` by inlier count, removing each plane's inliers before
    searching for the next (so small, tightly-flat patches like the hub
    still get found once the big panels around them are peeled off, rather
    than being buried under one dominant panel's inlier count). Each
    returned plane's in-plane extent is measured via 2D PCA of its own
    inliers, so it can be size-matched against a target patch, not just
    ranked by area."""
    rng = np.random.default_rng(seed)
    remaining = points
    planes = []
    for _ in range(n_planes):
        if len(remaining) < min_inliers:
            break
        best_count, best_inliers, best_normal = -1, None, None
        for _ in range(n_trials):
            i0, i1, i2 = rng.choice(len(remaining), 3, replace=False)
            p0, p1, p2 = remaining[i0], remaining[i1], remaining[i2]
            n = np.cross(p1 - p0, p2 - p0)
            n_len = np.linalg.norm(n)
            if n_len < 1e-9:
                continue
            n = n / n_len
            dist = np.abs((remaining - p0) @ n)
            inl = dist < dist_thresh
            count = int(inl.sum())
            if count > best_count:
                best_count, best_inliers, best_normal = count, inl, n
        if best_count < min_inliers:
            break
        inlier_pts = remaining[best_inliers]
        centroid = inlier_pts.mean(axis=0)
        centered = inlier_pts - centroid
        cov = (centered.T @ centered) / len(centered)
        eigvals, eigvecs = np.linalg.eigh(cov)
        normal, u, v = eigvecs[:, 0], eigvecs[:, 2], eigvecs[:, 1]
        extent = tuple(sorted((np.ptp(centered @ u), np.ptp(centered @ v))))
        planes.append({"centroid": centroid, "normal": normal, "extent": extent,
                        "n_inliers": best_count})
        remaining = remaining[~best_inliers]
    return planes


def find_hub_plane(points, hub_extent, n_sub=30_000, n_planes=10, dist_thresh=0.8,
                    n_candidates=4, seed=0):
    """Detect the scan's own copy of the nominal hub facets (see
    `hub_facet_extent`) by extracting the dominant planes with
    `_ransac_planes` and keeping the `n_candidates` whose in-plane extent
    best matches `hub_extent` -- picking by size match rather than by
    inlier count is what separates the (small) hub from the (much larger)
    outer panels that would otherwise dominate a plain RANSAC/PCA search."""
    rng = np.random.default_rng(seed)
    sub = points[rng.choice(len(points), min(n_sub, len(points)), replace=False)]
    planes = _ransac_planes(sub, n_planes=n_planes, dist_thresh=dist_thresh, seed=seed)
    for p in planes:
        p["extent_score"] = abs(p["extent"][0] - hub_extent[0]) + abs(p["extent"][1] - hub_extent[1])
    planes.sort(key=lambda p: p["extent_score"])
    return planes[:n_candidates]


def register_scan_via_hub(points, nominal_mesh, hub_extent, hub_centroid_nominal,
                           n_sub_ransac=30_000, n_planes=10, dist_thresh=0.8,
                           n_hub_candidates=4, n_sub_icp=20_000,
                           n_icp_coarse=15, n_icp_final=60, seed=0):
    """Coarse (hub-plane-referenced) + fine (ICP) rigid registration --
    more robust than `register_scan`'s whole-point-cloud PCA when the
    scan's overall covariance doesn't reliably pick out the true thickness
    axis (e.g. from non-uniform point density across panels of very
    different area). Uses the module's own central z=0 hub facets (flat
    regardless of the fold angle gamma) as a small, targeted geometric
    reference instead of a global statistical summary:

    1. `find_hub_plane` proposes candidate hub planes in the scan by
       matching in-plane extent, not by being the single largest plane.
    2. For each candidate, the plane normal is oriented towards the bulk
       of the remaining points (the module folds up away from its own
       base) and aligned to world z; the in-plane long axis (2D PCA of the
       full point cloud projected onto that plane) is aligned to nominal
       y, tried with both signs (the residual ambiguity once the hub
       normal is fixed).
    3. Every (hub candidate x sign) coarse transform gets a short ICP
       run; the lowest-cost one is refined further -- the hub-plane
       analogue of `register_scan`'s 4-way symmetry search, and every
       candidate's cost is kept as the same kind of robustness record.

    Returns (transform, aligned_points, icp_rms_mm, candidates).
    """
    rng = np.random.default_rng(seed)
    hub_planes = find_hub_plane(points, hub_extent, n_sub=n_sub_ransac, n_planes=n_planes,
                                 dist_thresh=dist_thresh, n_candidates=n_hub_candidates, seed=seed)
    if not hub_planes:
        raise RuntimeError("no hub-sized planar patch found in the scan -- "
                            "check dist_thresh/hub_extent or fall back to register_scan")

    overall_centroid = points.mean(axis=0)
    sub_icp = points[rng.choice(len(points), min(n_sub_icp, len(points)), replace=False)]

    candidates = []
    best = None
    for hub in hub_planes:
        n = hub["normal"]
        c = hub["centroid"]
        if (overall_centroid - c) @ n < 0:
            n = -n

        z = np.array([0.0, 0.0, 1.0])
        axis = np.cross(n, z)
        axis_len = np.linalg.norm(axis)
        if axis_len < 1e-8:
            R_align = np.eye(3) if n @ z > 0 else \
                trimesh.transformations.rotation_matrix(np.pi, [1.0, 0.0, 0.0])[:3, :3]
        else:
            angle = np.arccos(np.clip(n @ z, -1.0, 1.0))
            R_align = trimesh.transformations.rotation_matrix(angle, axis / axis_len)[:3, :3]

        pts_rot = (points - c) @ R_align.T
        xy = pts_rot[:, :2]
        xy_c = xy - xy.mean(axis=0)
        cov2 = (xy_c.T @ xy_c) / len(xy_c)
        _, eigvecs2 = np.linalg.eigh(cov2)
        long_axis = eigvecs2[:, 1]  # larger-eigenvalue in-plane direction

        for sign in (1.0, -1.0):
            lx, ly = sign * long_axis
            theta = np.pi / 2 - np.arctan2(ly, lx)
            R_z = trimesh.transformations.rotation_matrix(theta, [0.0, 0.0, 1.0])[:3, :3]
            R_total = R_z @ R_align

            T0 = np.eye(4)
            T0[:3, :3] = R_total
            T0[:3, 3] = np.asarray(hub_centroid_nominal) - R_total @ c

            matrix, _, cost = trimesh.registration.icp(
                sub_icp, nominal_mesh, initial=T0, max_iterations=n_icp_coarse,
                reflection=False, scale=False,
            )
            entry = {"hub_extent": hub["extent"], "sign": sign, "cost": float(cost), "matrix": matrix}
            candidates.append(entry)
            if best is None or cost < best["cost"]:
                best = entry

    matrix_final, _, cost_final = trimesh.registration.icp(
        sub_icp, nominal_mesh, initial=best["matrix"], max_iterations=n_icp_final,
        reflection=False, scale=False,
    )
    aligned_points = trimesh.transform_points(points, matrix_final)
    return matrix_final, aligned_points, float(np.sqrt(cost_final)), candidates


def refine_registration_to_hub_plane(aligned_points, e_x, e_y, xy_margin=2.0, z_tol=15.0,
                                      min_points=200):
    """Refine an already-aligned registration (register_scan's output) by
    anchoring specifically to the module's central z=0 hub -- the small
    flat facets bounded by e_x/e_y that stay exactly in the design
    xy-plane regardless of the fold angle gamma (facet_thickness_reference
    depends on this same fact). Whole-cloud ICP minimizes RMS error summed
    over the *entire* surface, which can tolerate a small residual tilt or
    z-offset if it reduces error elsewhere; this instead treats the one
    flat, geometrically unambiguous feature as ground truth for the z-axis
    -- exactly what a z-direction thickness measurement needs to be
    accurate about, and only viable now that `remove_floor_plane` keeps
    that region from being swamped by the scanning floor.

    Selects aligned points within `xy_margin` x (e_x, e_y) in x/y AND
    within `z_tol` of z=0 (excluding points from other panels that
    project into that xy footprint at a different height), fits a plane
    by total-least-squares, and returns the small additional rigid
    transform that rotates the neighbourhood about the hub's own centroid
    (so it doesn't introduce a spurious sideways shift) and re-zeros that
    centroid's height -- its in-plane (x, y) position is left alone, since
    nothing here provides independent evidence to correct that.

    Returns (delta_transform (4,4), info) -- compose as
    `delta_transform @ existing_transform`. If fewer than `min_points`
    hub points are found (e.g. this module's hub region was scanned too
    sparsely), returns (np.eye(4), info) with info["applied"] = False
    rather than fit an unreliable plane.
    """
    mask = (
        (np.abs(aligned_points[:, 0]) < e_x * xy_margin) &
        (np.abs(aligned_points[:, 1]) < e_y * xy_margin) &
        (np.abs(aligned_points[:, 2]) < z_tol)
    )
    pts = aligned_points[mask]
    if len(pts) < min_points:
        return np.eye(4), {"n_points": int(len(pts)), "applied": False}

    centroid = pts.mean(axis=0)
    centered = pts - centroid
    cov = (centered.T @ centered) / len(centered)
    _, eigvecs = np.linalg.eigh(cov)
    normal = eigvecs[:, 0]
    if normal[2] < 0:
        normal = -normal

    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(normal, z)
    axis_len = np.linalg.norm(axis)
    if axis_len < 1e-8:
        R = np.eye(3)
    else:
        angle = np.arccos(np.clip(normal @ z, -1.0, 1.0))
        R = trimesh.transformations.rotation_matrix(angle, axis / axis_len)[:3, :3]

    c_final = np.array([centroid[0], centroid[1], 0.0])
    delta = np.eye(4)
    delta[:3, :3] = R
    delta[:3, 3] = c_final - R @ centroid

    tilt_deg = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0.0, 1.0))))
    info = {"n_points": int(len(pts)), "applied": True, "tilt_deg": tilt_deg,
            "z_shift_mm": float(-(R @ centroid)[2]),
            "as_built_origin": centroid.tolist(),
            "hub_normal": normal.tolist()}
    return delta, info


def compute_z_thickness_field(mesh, n_samples=3000, side_wall_cos_thresh=0.15,
                               min_thickness=1.0, max_thickness=60.0, seed=0,
                               require_exit=False):
    """Z-direction (not normal-direction) material extent at `n_samples`
    points on `mesh`'s surface -- directly the quantity TM's extrusion
    vector (0,0,h) defines (`waterbomb/kinematics.py:86`), so comparable
    to h with NO projection onto a facet normal, unlike `compute_thickness_field`'s
    normal-direction measurement (see `facet_thickness_reference`).

    For each sample point, casts a ray straight down (if the local facet
    faces upward) or straight up (if it faces downward) and takes the
    z-distance to the mesh's own first self-intersection; points on
    near-vertical (side-wall) facets are skipped, same classification as
    `facet_thickness_reference`.

    `require_exit` matters when `mesh` is a RAW scan rather than the
    watertight reconstructed mesh. A raw scan of a module resting on the
    floor is missing much of its underside (scanner occlusion); where the
    launching wall's opposite face was never captured, the ray sails
    through the gap and its first hit is the NEXT surface below -- e.g.
    the hub top or a lower panel -- recording a spurious 20--30 mm
    "thickness" inside the validity window. Such overshoot hits strike an
    upward-facing surface (the ray ENTERS another solid: dot(direction,
    hit normal) < 0), whereas a genuine wall crossing EXITS through the
    wall's opposite face (dot > 0). With `require_exit=True` only exit
    hits are kept, so occlusion overshoot is rejected instead of reported
    as material. On a watertight extruded mesh the first hit is always an
    exit, so the flag is a no-op there.

    Returns (points, z_thickness), both filtered to valid rays within
    [`min_thickness`, `max_thickness`].
    """
    pts, face_idx = mesh.sample(n_samples, return_index=True, seed=seed)
    normals = mesh.face_normals[face_idx]
    cos_phi = np.abs(normals[:, 2])
    valid_side = cos_phi > side_wall_cos_thresh

    direction_sign = np.where(normals[:, 2] >= 0, -1.0, 1.0)
    directions = np.zeros_like(pts)
    directions[:, 2] = direction_sign
    origins = pts.copy()
    origins[:, 2] += direction_sign * 1e-3

    pts_v, origins_v, directions_v = pts[valid_side], origins[valid_side], directions[valid_side]
    locations, index_ray, index_tri = mesh.ray.intersects_location(
        origins_v, directions_v, multiple_hits=False)
    dist = np.abs(locations[:, 2] - origins_v[index_ray][:, 2])
    valid = (dist > min_thickness) & (dist < max_thickness)
    if require_exit:
        hit_normals = mesh.face_normals[index_tri]
        exiting = np.einsum("ij,ij->i", directions_v[index_ray], hit_normals) > 0
        valid &= exiting
    return pts_v[index_ray[valid]], dist[valid]


def nominal_bolt_hole_centers(wb):
    """Nominal bolt hole centers on this module's own outer surfaces --
    where the bolt shaft enters (`c_outer`) and exits through the plate's
    own thickness (`c_outer_proj`), from `thick_module_slits_extended_
    bolts`'s own `bolt_entries` (must be called first) -- mirrored into
    the full "E" module frame the same way `catalogue_surfaces` mirrors
    the panel mesh. A point needs no merge/dedup under mirroring (unlike a
    mesh's shared vertices), just `X * [sx, sy, 1]` per quadrant.

    Returns (N, 3) candidate hole-center positions: every mirrored copy of
    every bolt_entries point, regardless of whether *this specific*
    physical specimen actually has a hole there (an edge module in a real
    assembly may not be bolted on every side) -- `bolt_hole_deviation`
    below simply finds no match near the ones that don't apply.
    """
    quadrant_signs = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
    centers = []
    for entry in wb.bolt_entries:
        for p in (entry["c_outer"], entry["c_outer_proj"]):
            for sx, sy in quadrant_signs:
                centers.append(np.asarray(p, dtype=float) * np.array([sx, sy, 1.0]))
    return np.array(centers)


def bolt_hole_deviation(aligned_points, nominal_centers, search_radius=35.0,
                         ring_inner=13.0, ring_outer=25.0, min_ring_points=15):
    """As-built bolt hole center vs. nominal, per candidate: the true
    physical hole center is estimated as the centroid of scan points in an
    annulus [`ring_inner`, `ring_outer`] mm around the nominal position --
    chosen to sit outside the bolt head's own recess (d_head/2, default
    12 mm) on intact surrounding material, so its centroid is an unbiased
    estimate of the hole's true center under the assumption the hole
    itself is (at least approximately) circular. A candidate with fewer
    than `min_ring_points` nearby points is skipped -- no physical hole
    there in this specimen (an unused mirrored position), or too sparse a
    scan region to trust, not silently reported as zero deviation.

    Returns a list of {"nominal": (3,), "as_built": (3,), "distance_mm",
    "n_ring_points"} for every candidate that matched.
    """
    tree = cKDTree(aligned_points)
    results = []
    for c in nominal_centers:
        idx = tree.query_ball_point(c, search_radius)
        if not idx:
            continue
        local = aligned_points[idx]
        d = np.linalg.norm(local - c, axis=1)
        ring = local[(d > ring_inner) & (d < ring_outer)]
        if len(ring) < min_ring_points:
            continue
        as_built = ring.mean(axis=0)
        results.append({
            "nominal": c, "as_built": as_built,
            "distance_mm": float(np.linalg.norm(as_built - c)),
            "n_ring_points": int(len(ring)),
        })
    return results


def register_scan_similarity(points, transform_rigid, nominal_mesh, n_sub=20_000):
    """Diagnostic-only uniform-scale check: starting from the rigid
    `transform_rigid` (register_scan's result), allow a single global scale
    factor and re-run ICP. Report the fitted scale, not a transformed
    geometry -- kept separate from the rigid pipeline so a shrinkage signal
    never contaminates the shape-deviation metrics."""
    rng = np.random.default_rng(0)
    sub_all = trimesh.transform_points(points, transform_rigid)
    sub = sub_all[rng.choice(len(sub_all), min(n_sub, len(sub_all)), replace=False)]

    matrix, _, cost = trimesh.registration.icp(
        sub, nominal_mesh, initial=np.eye(4), max_iterations=40,
        reflection=False, scale=True,
    )
    scale = np.cbrt(np.linalg.det(matrix[:3, :3]))
    return {"scale": float(scale), "cost": float(cost)}


# ── Stage 3/4 -- manufactured (as-scanned) thickness field ────────────────

def decimate_mesh(mesh, target_triangles=100_000):
    """Quadric-edge-collapse decimation via open3d, for the raw scan mesh
    specifically: ray-casting (compute_thickness_field) and any other
    per-triangle query is ~300x faster on a ~100k-triangle decimation than
    on the raw 2-3M-triangle scan (measured), for the same thickness
    statistics (mean/median within noise) -- the physical panel shape
    varies over tens of mm, far coarser than either mesh resolution
    resolves, so nothing physically meaningful is lost. This is also the
    building block a lower-latency (live-scanning) version of this
    pipeline would need, since the raw scan resolution is far finer than
    any downstream measurement here actually requires."""
    import open3d as o3d

    o3mesh = o3d.geometry.TriangleMesh()
    o3mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
    o3mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
    simplified = o3mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)

    dec = trimesh.Trimesh(vertices=np.asarray(simplified.vertices),
                           faces=np.asarray(simplified.triangles), process=False)
    trimesh.repair.fix_normals(dec)
    return dec


def compute_thickness_field(scan_mesh, transform, n_samples=2000, min_thickness=1.0,
                             max_thickness=60.0, seed=0, decimate_target=100_000):
    """Local manufactured thickness of the cast panel, measured directly on
    the raw scan geometry (not the reconstructed/parametric mesh): for
    `n_samples` points on the scan surface, cast a ray inward along the
    local outward normal and take the distance to the mesh's own first
    self-intersection as the plate thickness there -- the physical
    definition of thickness for a thin folded shell, distinct from the
    point-to-nominal-surface deviation the other metrics report.

    `scan_mesh` is decimated first (`decimate_mesh`, pass `decimate_target
    =None` to skip and ray-cast the full-resolution mesh) -- ray-triangle
    queries are the pipeline's single slowest step at full resolution
    (minutes per module) and gain nothing from it, since the physical
    panel shape is far coarser than either mesh resolves. `transform`
    (typically `register_scan`'s result) is applied after decimation so
    the returned sample locations already live in the nominal frame.
    `scan_mesh` should be the Stage-1 cleaned mesh -- `load_scan(...,
    force_mesh=True)` or a fresh trimesh.load + merge_vertices +
    largest-component split -- since a point cloud alone has no surface to
    ray-cast against.

    Rays that fail to reasonably self-intersect (free edges, bolt holes,
    slit boundaries -- outside [`min_thickness`, `max_thickness`]) are
    dropped rather than reported as spurious thickness values.

    Also returns `phi_scan_deg`, the angle between each valid point's own
    LOCAL scan normal and world z -- needed downstream (see
    `filter_panel_thickness`) to compare the measured thickness against
    |h_vec . n| evaluated with the panel's *actual, as-built* normal, not
    its nominal one. Using the nominal normal there would silently fold a
    positioning/rotation deviation (the panel tilted to a different angle
    than designed) into what is reported as a thickness deviation, since
    |h_vec . n| depends on the normal as much as on any real thickness change --
    these are two physically distinct effects and must not be conflated.

    Returns (points, thickness, phi_scan_deg, normals), all filtered to
    valid rays -- `normals` is the full local unit normal vector at each
    point, needed by `filter_panel_thickness`'s azimuth-true orientation
    deviation (the polar angle phi_scan_deg alone discards the azimuthal
    direction of the tilt, which underestimates the true angle between
    scan and nominal normals wherever the two tilt toward different
    horizontal directions).
    """
    aligned = decimate_mesh(scan_mesh, decimate_target) if decimate_target else scan_mesh.copy()
    aligned.apply_transform(transform)

    pts, face_idx = aligned.sample(n_samples, return_index=True, seed=seed)
    normals = aligned.face_normals[face_idx]
    origins = pts - normals * 1e-3
    directions = -normals

    locations, index_ray, _ = aligned.ray.intersects_location(
        origins, directions, multiple_hits=False,
    )
    dist = np.linalg.norm(locations - origins[index_ray], axis=1)
    valid = (dist > min_thickness) & (dist < max_thickness)

    cos_phi_scan = np.abs(normals[index_ray][:, 2])
    phi_scan_deg = np.degrees(np.arccos(np.clip(cos_phi_scan, 0.0, 1.0)))

    return (pts[index_ray[valid]], dist[valid], phi_scan_deg[valid],
            normals[index_ray[valid]])


def extrusion_vector(h):
    """The design thickening vector h_vec = h*z_hat, i.e. `thick_module`'s
    fixed world-Z extrusion (kinematics.py:86)."""
    return np.array([0.0, 0.0, float(h)])


def normal_thickness(h, normals):
    """Perpendicular wall thickness carried by facets with unit normals
    `normals` under the fixed-vector extrusion: the extrusion vector
    projected onto each facet's own normal, i.e. the scalar thickening
    factor carried onto the normal, t = h*|n . z| = h*|n_z| -- the
    paper's h_ell(n_hat), read at a nominal facet's normal or at a scan
    point's own. It is h only where the facet is horizontal."""
    return np.abs(np.asarray(normals, dtype=float) @ extrusion_vector(h))


def facet_thickness_reference(X, faces, h, side_wall_cos_thresh=0.15):
    """Per-facet local design thickness, accounting for `thick_module`'s
    extrusion being a fixed world-Z vector `(0,0,h)` (kinematics.py:86),
    not an offset along each facet's own normal. Two parallel planes
    separated by that vector stand a *perpendicular* distance
    |h_vec . n| apart, n the facet's unit normal -- equal to h only where
    the facet is horizontal (the flat hub); every tilted panel's true,
    physically measurable wall thickness is smaller. For the default
    TMSEB parameters this is not a small correction: roughly half of the
    panel facets have |h_vec . n| in the 4.5-7.5 mm range, not 15 mm.

    Facets nearly perpendicular to z (the extrusion's own side walls, not
    a top/bottom panel surface -- |n_z| below `side_wall_cos_thresh`) are
    flagged invalid: a normal-direction ray there doesn't cross the panel
    at all, so "thickness" isn't a meaningful measurement.

    Also returns `phi_deg`, each facet's own tilt angle -- needed, together
    with `compute_thickness_field`'s per-point `phi_scan_deg`, to isolate a
    genuine orientation deviation ($\varphi_{\text{scan}}-\varphi_k$) as
    its own quantity, separate from thickness.

    Returns (h_local, is_panel, phi_deg, normals), one entry per polygon
    in `faces` -- `normals` is each facet's unit Newell normal (sign per
    the polygon's own winding; consumers comparing directions use
    |dot products|, so the sign convention never matters downstream).
    """
    X = np.asarray(X, dtype=float)
    h_vec = extrusion_vector(h)
    h_local = np.zeros(len(faces))
    is_panel = np.zeros(len(faces), dtype=bool)
    phi_deg = np.zeros(len(faces))
    normals = np.zeros((len(faces), 3))
    for i, face in enumerate(faces):
        pts = X[face]
        n = np.zeros(3)
        for k in range(len(pts)):
            p1, p2 = pts[k], pts[(k + 1) % len(pts)]
            n += np.cross(p1, p2)
        n_len = np.linalg.norm(n)
        if n_len < 1e-9:
            continue
        n = n / n_len
        cos_phi = abs(n[2])
        h_local[i] = abs(h_vec @ n)
        is_panel[i] = cos_phi > side_wall_cos_thresh
        phi_deg[i] = np.degrees(np.arccos(np.clip(cos_phi, 0.0, 1.0)))
        normals[i] = n
    return h_local, is_panel, phi_deg, normals


def filter_panel_thickness(points, thickness, phi_scan_deg, nominal_mesh, faces, tri_face_id, h,
                            side_wall_cos_thresh=0.15, relative_bounds=(0.3, 2.5),
                            scan_normals=None):
    """Annotate `compute_thickness_field`'s raw (points, thickness,
    phi_scan_deg) with the per-point local design reference, and
    critically, DECOMPOSE the naive "t vs. nominal target" comparison into
    two physically independent quantities that must not be conflated:

    - **orientation_deviation_deg** $= \\varphi_{\\text{scan}}(p) -
      \\varphi_{\\text{nom}}(k(p))$ -- how much the panel's *actual* local
      angle differs from the nominal facet's angle. A pure positioning/
      rotation effect (Method 2's own facet-level tilt, §6.3, is the same
      quantity averaged over a facet instead of per ray-cast point).
    - **material_deviation** $= t(p) - |h_vec . n_{\\text{scan}}(p)|$
      -- the measured thickness compared against the design target
      evaluated with the panel's *own as-built normal*, not the nominal
      one. This is the thickness-only deviation: since both sides of the
      subtraction use the SAME (scan) normal, a rotated-but-correctly-thick
      panel contributes ~zero here, whereas comparing against
      $|h_vec . n_{\\text{nom}}|$ (the naive `h_local`, still returned
      below for reference/comparison) would misread that rotation as a
      thickness error purely through the projection being taken on the
      wrong normal.

    Also drops points whose raw thickness falls outside
    `relative_bounds` x h_local -- a fixed absolute cutoff (as used inside
    `compute_thickness_field`) isn't tight enough on a *folded* module: a
    ray that misses its own panel's opposite face can travel through the
    open fold cavity and hit a distant, unrelated panel, and since h_local
    itself ranges ~4.5-15 mm across facets, a single global bound like
    "under 60 mm" is far too permissive for a tilted panel whose real
    target is ~5 mm.

    If `scan_normals` (the full per-point unit normals from
    `compute_thickness_field`) is given, ALSO computes the azimuth-true
    orientation deviation
        orientation_full_deg = arccos(|n_scan . n_nominal(k(p))|),
    the actual 3D angle between the scan's local normal and the nominal
    facet's normal. The polar-angle difference `orientation_deviation_deg`
    equals this exactly when both normals tilt within the same vertical
    plane (true for most panels, whose fold rotates about one fixed
    axis), but is only a LOWER BOUND wherever scan and nominal tilt
    toward different horizontal directions -- two normals both 30 deg
    from vertical but toward +x and +y respectively differ by ~41 deg
    while their polar angles agree. Both are returned so the size of
    that azimuthal blind spot is itself measurable. |dot| makes the
    result insensitive to either normal's sign convention.

    Returns (points, thickness, h_local, phi_nominal_deg,
    orientation_deviation_deg, material_deviation, orientation_full_deg),
    all filtered to valid panel points within bounds;
    `orientation_full_deg` is None when `scan_normals` is None.
    """
    h_local_facet, is_panel_facet, phi_nom_facet, n_facet = facet_thickness_reference(
        nominal_mesh.vertices, faces, h, side_wall_cos_thresh)
    _, _, triangle_ids = nominal_mesh.nearest.on_surface(points)
    facet_ids = tri_face_id[triangle_ids]
    h_local = h_local_facet[facet_ids]
    phi_nominal_deg = phi_nom_facet[facet_ids]

    lo, hi = relative_bounds
    keep = is_panel_facet[facet_ids] & (thickness > lo * h_local) & (thickness < hi * h_local)

    if scan_normals is not None:
        t_analytical = normal_thickness(h, scan_normals)
    else:
        # |h_vec . n| = h|n_z| = h cos(phi_scan), so the angle alone suffices
        t_analytical = h * np.cos(np.radians(phi_scan_deg))
    material_deviation = thickness - t_analytical
    orientation_deviation_deg = phi_scan_deg - phi_nominal_deg

    orientation_full_deg = None
    if scan_normals is not None:
        cos_full = np.abs(np.einsum("ij,ij->i", scan_normals, n_facet[facet_ids]))
        orientation_full_deg = np.degrees(np.arccos(np.clip(cos_full, 0.0, 1.0)))[keep]

    return (points[keep], thickness[keep], h_local[keep], phi_nominal_deg[keep],
            orientation_deviation_deg[keep], material_deviation[keep],
            orientation_full_deg)


def thickness_deviation_stats(thickness, nominal_h):
    """Manufactured-vs-nominal thickness deviation stats -- same summary
    shape as `deviation_stats`, but against the design thickness `h`
    (TMSEB's nominal_h) rather than a point-to-surface field. `nominal_h`
    may be a scalar or a per-point array (e.g. from
    `filter_panel_thickness`'s h_local) -- both broadcast the same way."""
    d = np.asarray(thickness, dtype=float) - nominal_h
    abs_d = np.abs(d)
    return {
        "n_points": int(len(d)),
        "mean_thickness": float(np.mean(thickness)),
        "mean_signed_dev": float(d.mean()),
        "rms_dev": float(np.sqrt((d ** 2).mean())),
        "max_abs_dev": float(abs_d.max()),
        "p95_abs_dev": float(np.percentile(abs_d, 95)),
        "std": float(d.std()),
    }


# ── Stage 4 -- deviation metrics (QA / registration diagnostics) ──────────

def deviation_field(aligned_points, nominal_mesh):
    """Signed point-to-surface deviation of each aligned scan point against
    `nominal_mesh` (positive = outside/excess material, negative =
    inside/missing material). Returns (signed_distance, closest_points,
    triangle_ids)."""
    closest, distance, triangle_ids = closest_on_surface(nominal_mesh, aligned_points)
    normals = nominal_mesh.face_normals[triangle_ids]
    sign = np.sign(np.einsum("ij,ij->i", aligned_points - closest, normals))
    sign[sign == 0] = 1.0
    return sign * distance, closest, triangle_ids


def deviation_stats(signed_distance):
    """Mean/RMS/max/p95/std of a signed deviation field, mm."""
    d = np.asarray(signed_distance, dtype=float)
    abs_d = np.abs(d)
    return {
        "n_points": int(len(d)),
        "mean_signed": float(d.mean()),
        "rms": float(np.sqrt((d ** 2).mean())),
        "max_abs": float(abs_d.max()),
        "p95_abs": float(np.percentile(abs_d, 95)),
        "std": float(d.std()),
    }


def hausdorff_distance(aligned_points, nominal_mesh, n_nominal_samples=20_000, seed=0):
    """Two-sided (scan->nominal, nominal->scan) Hausdorff distance, mm.
    scan->nominal is exact (point-to-surface); nominal->scan is
    point-to-nearest-sample (the scan is a point cloud, not a surface), so
    it's an upper-bound approximation that tightens as the scan sample
    density increases."""
    _, d_scan_to_nom, _ = closest_on_surface(nominal_mesh, aligned_points)
    nom_samples = nominal_mesh.sample(n_nominal_samples, seed=seed)
    d_nom_to_scan, _ = cKDTree(aligned_points).query(nom_samples, k=1)
    return {
        "scan_to_nominal_max": float(d_scan_to_nom.max()),
        "nominal_to_scan_max": float(d_nom_to_scan.max()),
        "hausdorff": float(max(d_scan_to_nom.max(), d_nom_to_scan.max())),
    }


# ── Stage 3, Method 1 -- constrained parametric reconstruction ────────────

#: Jacobian of the Method 1 residuals (fit_parameters `jac`): "analytic" = exact derivatives of the closest-point
#: distances from the closed-form geometry (fit_jacobian, waterbomb.symmetric.derivatives), "2-point" = forward
#: differences of least_squares, one rebuild of the solid per parameter (former)
FIT_JACOBIANS = ("analytic", "2-point")

#: a scan point whose nearest point lies this far inside its triangle (barycentric coordinate) is a face hit
_FACE_HIT = 1e-9


def _plane_rows(points, closest, distance, tri_ids, mesh, planes, tol_n=1e-7, tol_d=1e-4):
    """Rows of the Jacobian for the points whose nearest point lies inside a triangle of `mesh` on one of the
    closed-form facet planes (n_k, delta_k, dn_k, ddelta_k of derivatives.facet_planes):
    d_j = |n_k . x_j - delta_k|, so dd_j/dp = s_j (dn_k^T x_j - ddelta_k), s_j = sign(n_k . x_j - delta_k).
    Returns (rows, J_rows); the other points (edge or vertex hits, faces of the slots, the bolt openings and the
    trims, which are not facet planes) are left to differences."""
    N = np.array([q[0] for q in planes])
    dlt = np.array([q[1] for q in planes])
    tri = mesh.triangles[tri_ids]
    bary = trimesh.triangles.points_to_barycentric(tri, closest)
    face_hit = (bary > _FACE_HIT).all(axis=1) & (distance > 0)
    # the facet plane of every triangle (one match; coplanar facets must agree in their derivatives)
    n_t, c_t = mesh.face_normals, mesh.triangles_center
    match = (np.abs(np.abs(n_t @ N.T) - 1.0) < tol_n) & (np.abs(c_t @ N.T - dlt) < tol_d)
    k_of = np.full(len(n_t), -1)
    for t in np.flatnonzero(match.any(axis=1)):
        ks = np.flatnonzero(match[t])
        k0 = ks[0]
        same = all(np.allclose(planes[k][2] * np.sign(N[k] @ N[k0]), planes[k0][2], atol=1e-12)
                   and np.allclose(planes[k][3] * np.sign(N[k] @ N[k0]), planes[k0][3], atol=1e-9) for k in ks[1:])
        if same:
            k_of[t] = k0
    k = k_of[tri_ids]
    rows = np.flatnonzero(face_hit & (k >= 0))
    kr = k[rows]
    x = points[rows]
    s = np.sign(np.einsum("ij,ij->i", N[kr], x) - dlt[kr])
    dn = np.stack([planes[q][2] for q in kr])                     # (m, 3, n_p)
    dd = np.stack([planes[q][3] for q in kr])                     # (m, n_p)
    J = s[:, None] * (np.einsum("mcp,mc->mp", dn, x) - dd)
    return rows, J


def fit_jacobian(x, sub, base_kwargs, free_params, kind="TMSEB", part=0, slit_factor=0.5, builder=None,
                 bounds=None, info=None):
    """Exact Jacobian dd/dp (len(sub), len(free_params)) of the Method 1 residuals at x.

    The derivatives of the module come from waterbomb.symmetric.derivatives (dual numbers on the closed form).
    Envelope theorem: d_j(p) = min_y |x_j - y|, y on the solid, so dd_j/dp = -u_j . dy_j/dp with u_j the unit
    vector from the nearest point y_j to x_j and y_j moved with the surface at fixed surface coordinates.
      builder None (the catalogue solid): every triangle is a triangle of closed-form nodes, so with the
        barycentric coordinates lambda_j of y_j, dy_j/dp = sum_i lambda_ji dX_i/dp, exact for face, edge and
        vertex hits.
      builder S(p) (scan_pipeline.fit_solid, a CSG solid): the points on a closed-form facet plane get the plane
        derivative (_plane_rows); the rest (slots, bolt openings, trims, edge hits) get forward differences of
        their distances, one rebuild of S(p) per parameter, step as least_squares' "2-point".
    `info` (dict) receives n_exact / n_diff."""
    from . import derivatives as dv
    kwargs = dict(base_kwargs)
    kwargs.update(zip(free_params, x))
    Xc, Fc, dXc = dv.catalogue_jacobian(kwargs, kind=kind, part=part, params=tuple(free_params),
                                        slit_factor=slit_factor)
    n_p = len(free_params)
    if builder is None:
        mesh, Xm, _, _ = build_nominal_mesh(kwargs, kind=kind, part=part, slit_factor=slit_factor)
        if Xm.shape != Xc.shape or np.max(np.abs(Xm - Xc)) > 1e-9:
            raise RuntimeError("catalogue nodes of the mesh and of the derivative build differ")
        closest, distance, tri_ids = closest_on_surface(mesh, sub)
        bary = trimesh.triangles.points_to_barycentric(mesh.triangles[tri_ids], closest)
        dY = np.einsum("mk,mkcp->mcp", bary, dXc[mesh.faces[tri_ids]])
        with np.errstate(invalid="ignore", divide="ignore"):
            u = (sub - closest) / distance[:, None]
        J = -np.einsum("mc,mcp->mp", np.nan_to_num(u), dY)
        if info is not None:
            info.update(n_exact=len(sub), n_diff=0)
        return J
    mesh = builder(kwargs)
    closest, distance, tri_ids = closest_on_surface(mesh, sub)
    rows, J_rows = _plane_rows(sub, closest, distance, tri_ids, mesh, dv.facet_planes(Xc, dXc, Fc))
    J = np.empty((len(sub), n_p))
    J[rows] = J_rows
    rest = np.setdiff1d(np.arange(len(sub)), rows)
    if len(rest):
        eps = np.finfo(float).eps ** 0.5
        for i, k in enumerate(free_params):
            h = eps * max(1.0, abs(x[i]))
            if bounds is not None and x[i] + h > bounds[1][i]:
                h = -h                                             # step back from the upper bound
            kw = dict(kwargs)
            kw[k] = x[i] + h
            _, d_h, _ = closest_on_surface(builder(kw), sub[rest])
            J[rest, i] = (d_h - distance[rest]) / h
    if info is not None:
        info.update(n_exact=len(rows), n_diff=len(rest))
    return J


def fit_parameters(aligned_points, base_kwargs, free_params=PARAM_NAMES,
                    kind="TMSEB", part=0, slit_factor=0.5, n_sub=20_000,
                    bounds_rel=0.15, seed=0, builder=None, jac="2-point"):
    """`jac`: "2-point" (default, the former forward differences of least_squares) or "analytic"
    (fit_jacobian: exact derivatives from the closed-form geometry; see FIT_JACOBIANS).

    `builder`: None builds the solid of every evaluation as the TMSEB
    catalogue mesh (build_nominal_mesh, the former path); a callable
    kwargs -> trimesh builds it instead, e.g. the solid S(p) of the paper,
    Sec. 3.7 (scan_pipeline.fit_solid).

    Nonlinear least-squares fit of the TMSEB generating parameters to
    the (already rigidly aligned, pose fixed) scan points -- Method 1 of
    the reconstruction: the output is a corrected instance of the same
    parametric CAD model, watertight and topologically identical to the
    nominal mesh, so it's usable in FE (via `waterbomb/atena.py`) exactly
    like the nominal geometry is.

    Bounded to +-`bounds_rel` of each starting value (default 15%) as a
    divergence guard, not a real prior -- real casting/manufacturing
    deviations are expected to be far smaller. `gamma` is additionally
    clamped inside its valid (0, pi/2) domain regardless of bounds_rel.

    Parameter uncertainty is the standard asymptotic nonlinear-regression
    covariance from the fit's Jacobian at the optimum,
    Cov = (sum(residuals^2)/dof) * inv(J^T J), i.e. a 1-sigma value per
    parameter -- valid under the usual local-linearity assumption, which
    should be noted wherever these numbers are reported.

    Returns a dict: free_params, fitted_kwargs, param_values, param_std,
    rms_before/rms_after (mm, on the same point subsample), and the raw
    scipy `OptimizeResult` under "result".
    """
    rng = np.random.default_rng(seed)
    sub = aligned_points[rng.choice(len(aligned_points), min(n_sub, len(aligned_points)),
                                     replace=False)]

    x0 = np.array([base_kwargs[p] for p in free_params], dtype=float)
    lo, hi = x0 * (1 - bounds_rel), x0 * (1 + bounds_rel)
    if "gamma" in free_params:
        i = free_params.index("gamma")
        lo[i], hi[i] = max(lo[i], 1e-3), min(hi[i], np.pi / 2 - 1e-3)

    def residuals(x):
        kwargs = dict(base_kwargs)
        kwargs.update(zip(free_params, x))
        if builder is None:
            mesh, *_ = build_nominal_mesh(kwargs, kind=kind, part=part, slit_factor=slit_factor)
        else:
            mesh = builder(kwargs)
        _, distance, _ = closest_on_surface(mesh, sub)
        return distance

    if jac not in FIT_JACOBIANS:
        raise ValueError(f"jac = {jac!r}, one of {FIT_JACOBIANS}")
    jac_info = {}

    def jacobian(x):
        return fit_jacobian(x, sub, base_kwargs, free_params, kind=kind, part=part, slit_factor=slit_factor,
                            builder=builder, bounds=(lo, hi), info=jac_info)

    r0 = residuals(x0)
    result = least_squares(residuals, x0, bounds=(lo, hi), method="trf",
                           jac=jacobian if jac == "analytic" else "2-point")

    dof = max(len(result.fun) - len(x0), 1)
    residual_var = float((result.fun ** 2).sum() / dof)
    try:
        param_std = np.sqrt(np.diag(residual_var * np.linalg.inv(result.jac.T @ result.jac)))
    except np.linalg.LinAlgError:
        param_std = np.full(len(x0), np.nan)

    fitted_kwargs = dict(base_kwargs)
    fitted_kwargs.update(zip(free_params, result.x))

    # bound activity: an optimum on a box edge is a statement about the box,
    # not about the specimen, and least_squares reports success either way
    tol = 1e-6 * np.abs(x0)
    at_bound = [p for p, x, l, u, t in zip(free_params, result.x, lo, hi, tol)
                if abs(x - l) < t or abs(u - x) < t]

    return {
        "free_params": list(free_params),
        "fitted_kwargs": fitted_kwargs,
        "param_values": result.x.tolist(),
        "param_std": param_std.tolist(),
        "bounds_rel": float(bounds_rel),
        "lower": lo.tolist(), "upper": hi.tolist(),
        "at_bound": at_bound,
        "rms_before": float(np.sqrt((r0 ** 2).mean())),
        "rms_after": float(np.sqrt((result.fun ** 2).mean())),
        "jac": jac,
        "jac_rows": dict(jac_info),
        "result": result,
    }


# ── Stage 3, Method 2 -- piecewise-planar (panel-wise) refinement ─────────

def assign_points_to_facets(aligned_points, mesh, tri_face_id):
    """Nearest-facet assignment of scan points against `mesh` (typically
    the Method-1 refit, so Method 2 corrects around an already-good global
    fit). Returns (facet_ids, distance) -- facet_ids indexes into the
    polygon `faces` list via `tri_face_id`, not into mesh.faces."""
    _, distance, triangle_ids = closest_on_surface(mesh, aligned_points)
    return tri_face_id[triangle_ids], distance


def fit_facet_planes(aligned_points, facet_ids, faces, min_points=30):
    """Per-facet best-fit plane by total-least-squares (PCA on the
    assigned point cluster; the normal is the eigenvector of smallest
    eigenvalue of the centred-point covariance -- orthogonal regression,
    not a height-field fit, so it's agnostic to the facet's own
    orientation). Facets with fewer than `min_points` assigned scan points
    (e.g. bolt-hole rims, small slit tabs) are simply omitted; the caller
    falls back to the base mesh there. Returns {facet_index: (centroid,
    unit_normal)}."""
    planes = {}
    for facet_idx in range(len(faces)):
        pts = aligned_points[facet_ids == facet_idx]
        if len(pts) < min_points:
            continue
        centroid = pts.mean(axis=0)
        centered = pts - centroid
        cov = (centered.T @ centered) / len(centered)
        eigvals, eigvecs = np.linalg.eigh(cov)
        planes[facet_idx] = (centroid, eigvecs[:, 0])
    return planes


def facet_placement_deviation(X_nom, faces_nom, planes, mesh=None, tri_face_id=None):
    """Positioning deviation of each facet -- where the panel *sits*,
    decomposed from `fit_facet_planes`'s own as-built plane fits into the
    two independent rigid-motion components, deliberately excluding
    thickness (a same-facet top/bottom pairing question, answered instead
    by `compute_thickness_field`/`compute_z_thickness_field`):

    - **tilt_deg**: how much the panel is bent/rotated relative to the
      design, purely the angle between the as-built and nominal normals,
      $\\theta_k=\\arccos(|\\hat{\\mathbf n}_k^{\\text{fit}}\\cdot
      \\hat{\\mathbf n}_k^{\\text{nom}}|)$ (absolute value since a plane
      normal's sign is arbitrary -- only its orientation matters here).
    - **offset_mm**: how far the panel has translated, the signed
      perpendicular distance from the as-built centroid to the *nominal*
      plane, $(\\mathbf c_k^{\\text{fit}}-\\mathbf c_k^{\\text{nom}})
      \\cdot\\hat{\\mathbf n}_k^{\\text{nom}}$ -- positive means the panel
      sits outward of where the design puts it.

    Together these are the "did this panel end up somewhere else"
    question, as distinct from "is this panel's own material thicker or
    thinner than intended" (thickness). Facets without a fitted plane (too
    few assigned scan points) are simply absent, same convention as
    `fit_facet_planes`/`reconstruct_from_planes`.

    The polygon loops are wound either way, so the Newell normal is turned
    to agree with the outward normals of the facet's own triangles in
    `mesh` (outward by `orient_outward`) whenever `mesh` and its
    `tri_face_id` are given; without them the sign of offset_mm follows the
    winding of each loop.

    Returns {facet_index: {"tilt_deg": ..., "offset_mm": ...}}.
    """
    deviations = {}
    for f_idx, (centroid_fit, normal_fit) in planes.items():
        pts = X_nom[faces_nom[f_idx]]
        centroid_nom = pts.mean(axis=0)
        n_nom = np.zeros(3)
        for k in range(len(pts)):
            p1, p2 = pts[k], pts[(k + 1) % len(pts)]
            n_nom += np.cross(p1, p2)
        n_nom /= np.linalg.norm(n_nom)
        if mesh is not None and tri_face_id is not None:
            own = np.asarray(tri_face_id) == f_idx
            if own.any() and n_nom @ mesh.face_normals[own].sum(axis=0) < 0:
                n_nom = -n_nom
        cos_angle = np.clip(np.abs(normal_fit @ n_nom), 0.0, 1.0)
        tilt_deg = float(np.degrees(np.arccos(cos_angle)))
        offset_mm = float((centroid_fit - centroid_nom) @ n_nom)
        deviations[f_idx] = {"tilt_deg": tilt_deg, "offset_mm": offset_mm}
    return deviations


def reconstruct_from_planes(X, faces, planes, max_shift=50.0):
    """Method 2 -- recompute every mesh vertex as the intersection of its
    adjacent as-built facet planes (least-squares solve of `n @ v = n @
    centroid` over every fitted plane touching that vertex). A vertex
    touching fewer than 3 fitted planes (mesh boundary, bolt-hole rim, or a
    facet that fell short of `fit_facet_planes`' min_points) keeps its
    input position unchanged -- same connectivity as `X`/`faces` throughout,
    only vertex positions change, so the result stays directly usable
    wherever the nominal mesh was.

    A 3-plane solve is only well-conditioned when the planes meet at a
    genuinely 3D corner; where two of a vertex's fitted planes are nearly
    parallel (noisy panels close to coplanar, or a facet whose fit is
    itself marginal), the intersection point can shoot arbitrarily far
    away. Any solve landing more than `max_shift` mm from the vertex's
    input position -- far beyond any plausible manufacturing deviation at
    this part scale -- is treated as ill-conditioned and discarded in
    favour of the input position, the same fallback already used for
    vertices with too few planes.

    Returns (X_reconstructed, n_planes_per_vertex) -- the latter is the
    "how much of the mesh actually got corrected vs. fell back" record
    (a vertex whose solve was discarded for exceeding max_shift is counted
    as if it had fewer than 3 planes, i.e. not corrected).
    """
    X = np.asarray(X, dtype=float)
    vertex_faces = [[] for _ in range(len(X))]
    for f_idx, face in enumerate(faces):
        if f_idx not in planes:
            continue
        for v in face:
            vertex_faces[v].append(f_idx)

    X_out = X.copy()
    n_planes_per_vertex = np.zeros(len(X), dtype=int)
    for v_idx, f_list in enumerate(vertex_faces):
        if len(f_list) < 3:
            continue
        normals = np.array([planes[f][1] for f in f_list])
        offsets = np.array([planes[f][1] @ planes[f][0] for f in f_list])
        sol, *_ = np.linalg.lstsq(normals, offsets, rcond=None)
        if np.linalg.norm(sol - X[v_idx]) > max_shift:
            continue
        X_out[v_idx] = sol
        n_planes_per_vertex[v_idx] = len(f_list)

    return X_out, n_planes_per_vertex


# ── Stage 3, Method 3 -- free-form cross-check (topology-agnostic) ────────

def poisson_reconstruct(aligned_points, base_mesh, depth=9, density_quantile_trim=0.02,
                         k_normal=30):
    """Method 3 -- Poisson surface reconstruction (Kazhdan, Bolitho & Hoppe
    2006) directly from the aligned scan points, with no assumption about
    panel flatness or the known facet topology. This is the independent
    check on whether Method 2's piecewise-planar assumption is adequate,
    not the FE geometry itself -- a free-form mesh doesn't preserve the
    bolt-hole/reinforcement topology the rest of the pipeline depends on.

    Normals are estimated locally (open3d PCA over `k_normal` neighbours,
    direction only) then sign-oriented using the nearest `base_mesh` facet
    normal as a hint -- more robust than blind tangent-plane propagation on
    a real, possibly non-manifold, scan. Low-density (over-extrapolated,
    i.e. Poisson filling in past where points actually support the
    surface) regions are trimmed using Poisson's own density output at the
    `density_quantile_trim` quantile.

    Requires `open3d` (not one of the repo's existing dependencies --
    installed for this pipeline specifically).

    Returns (trimesh.Trimesh, densities) -- the trimmed reconstruction and
    the raw per-vertex density array, kept so the trim can be inspected
    rather than trusted blindly.
    """
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(aligned_points)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k_normal))

    _, _, triangle_ids = base_mesh.nearest.on_surface(aligned_points)
    hint_normals = base_mesh.face_normals[triangle_ids]
    est_normals = np.asarray(pcd.normals)
    flip = np.einsum("ij,ij->i", est_normals, hint_normals) < 0
    est_normals[flip] *= -1
    pcd.normals = o3d.utility.Vector3dVector(est_normals)

    o3d_mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    densities = np.asarray(densities)
    keep = densities >= np.quantile(densities, density_quantile_trim)
    o3d_mesh.remove_vertices_by_mask(~keep)
    o3d_mesh.remove_unreferenced_vertices()

    mesh = trimesh.Trimesh(
        vertices=np.asarray(o3d_mesh.vertices),
        faces=np.asarray(o3d_mesh.triangles),
        process=False,
    )
    return mesh, densities


def compare_reconstructions(mesh_a, mesh_b, n_samples=50_000, seed=0):
    """Point-to-surface deviation of a `n_samples` surface sample of
    `mesh_a` against `mesh_b` -- used to compare the Method-3 free-form
    reconstruction against the Method-1+2 result (or any other mesh pair),
    via the same `deviation_stats` summary used for the scan-vs-nominal
    numbers."""
    sample = mesh_a.sample(n_samples, seed=seed)
    signed, _, _ = deviation_field(sample, mesh_b)
    return deviation_stats(signed)


# ── Stage 4 -- cross-module statistics ─────────────────────────────────────

def interpolate_to_mesh_vertices(mesh_vertices, sample_points, sample_values, k=20):
    """Smooth a scattered per-point measurement (a deviation or thickness
    field, thousands of points) onto a small mesh's own vertices (the
    reconstructed module mesh has ~162) by inverse-distance-weighted
    averaging of each vertex's `k` nearest sample points. This is what
    every heatmap in the notebook renders -- a coloured *surface* with a
    few hundred vertices, not a plot of every sample point, which is both
    the physically appropriate view (the field is a property of the
    surface, not of individual scan points) and far cheaper to render,
    save, and interact with. The same building block a live/low-latency
    version of this pipeline would update every frame, since it only
    needs to touch the small reconstructed mesh, not the raw scan.

    Returns (n_vertices,) float array, one interpolated value per vertex.
    """
    tree = cKDTree(sample_points)
    k = min(k, len(sample_points))
    dist, idx = tree.query(mesh_vertices, k=k)
    dist = np.atleast_2d(dist).reshape(len(mesh_vertices), k)
    idx = np.atleast_2d(idx).reshape(len(mesh_vertices), k)
    weights = 1.0 / np.maximum(dist, 1e-6)
    weights /= weights.sum(axis=1, keepdims=True)
    return (weights * sample_values[idx]).sum(axis=1)


def cross_module_stats(fits, param_names=PARAM_NAMES):
    """Mean / std / coefficient of variation of each fitted parameter
    across a list of per-module `fit_parameters()` results (one per
    replicate module, e.g. M1-M4). Quantifies manufacturing repeatability
    across castings, distinct from any single module's own fit-uncertainty
    (`param_std` inside each individual result) -- compare the two to check
    that cross-module variation isn't just registration/fit noise."""
    out = {}
    for p in param_names:
        v = np.array([f["fitted_kwargs"][p] for f in fits], dtype=float)
        std = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        out[p] = {
            "mean": float(v.mean()),
            "std": std,
            "cv": float(std / abs(v.mean())) if len(v) > 1 and v.mean() != 0 else float("nan"),
            "values": v.tolist(),
        }
    return out


# ── Stage 5 -- FE export ────────────────────────────────────────────────────

def _build_lines_surfaces(faces):
    """(lines, surfaces) from a polygon-face list: `lines` is the deduped
    undirected edge list [[v0, v1], ...] (an edge shared by two adjacent
    faces reuses the same line, matching how a real brep is built from
    shared edges), `surfaces` is one loop of line indices per face."""
    edge_index = {}
    lines, surfaces = [], []
    for face in faces:
        n = len(face)
        surf = []
        for k in range(n):
            a, b = face[k], face[(k + 1) % n]
            key = (a, b) if a < b else (b, a)
            if key not in edge_index:
                edge_index[key] = len(lines)
                lines.append([a, b])
            surf.append(edge_index[key])
        surfaces.append(surf)
    return lines, surfaces


def export_fe_surfaces(wb, X, faces, filepath, layer_name="as_built", prefix="ab_",
                        scale=1e-3):
    """Stage 5 -- write the reconstructed (Method 1+2, or nominal) module
    OUTER SURFACE as an ATENA script, reusing
    `WaterbombModule.create_atena_file` (waterbomb/atena.py:433) directly.
    Works because `X`/`faces` share the reconstructed mesh's exact topology
    with the nominal model (Method 2 only moves vertices, Method 1 rebuilds
    through the same pipeline) -- so the points/lines/surfaces construction
    below is the same one the nominal export already implies, just built
    from an arbitrary vertex array instead of the module's own internal
    state. `create_atena_file` itself doesn't reference `wb` at all (any
    WaterbombModule instance works); `scale` matches the mm -> m convention
    the rest of the repo's ATENA exports already use.

    Does NOT include bolts or reinforcement -- those are built from
    cylindrical/curved primitives tied to the module's internal state in
    `create_atena_assembly_file`, not simply re-derivable from a corrected
    vertex array. For now this exports the concrete solid's outer surface
    only; bolts/reinforcement on the as-built geometry are a follow-up.
    """
    lines, surfaces = _build_lines_surfaces(faces)
    geometries = [{
        "points": np.asarray(X, dtype=float) * scale,
        "lines": lines,
        "surfaces": surfaces,
        "layer_name": layer_name,
        "prefix": prefix,
    }]
    wb.create_atena_file(geometries, filepath)
    return filepath


def _poly_design(uv, order):
    """Polynomial design matrix in the in-plane coordinates (u, v):
    order 1 -> [1, u, v]; order 2 adds [u^2, u v, v^2]; order 3 adds the
    four cubic monomials."""
    u, v = uv[:, 0], uv[:, 1]
    cols = [np.ones(len(u)), u, v]
    if order >= 2:
        cols += [u * u, u * v, v * v]
    if order >= 3:
        cols += [u ** 3, u * u * v, u * v * v, v ** 3]
    return np.column_stack(cols)


def facet_pair_decomposition(points, sd_values, X, faces, nominal_mesh,
                             tri_face_id, h, order=2, min_points=10,
                             side_wall_cos_thresh=0.15):
    """Face-resolved decomposition of the signed surface deviation with
    an INDEPENDENT low-order polynomial model per face of each wall.

    The catalogue mesh stores each panel's upper and lower surfaces as
    separate polygon facets, vertically paired by the fixed extrusion
    vector (0,0,h). Nothing guarantees that the two faces of a wall
    deform symmetrically -- the two mould halves deflect independently --
    and a deflecting mould half is a bent plate, so neither face's
    deviation is linear across the panel. Each face f therefore gets its
    own polynomial of degree `order` (default 2) in the wall's common
    in-plane frame (u, v), centred on the wall centroid:

        u_f(x) ~= a_f + g_f . x + 1/2 x^T H_f x   (+ cubic terms if order=3)

    where u_f is the face's deviation converted to a COMMON sign
    convention (displacement along the pair axis, positive toward the
    upper face: u = +d on the upper facet, -d on the lower facet, d the
    outward-signed deviation_field value). a_f is the face's value at the
    centroid, g_f its gradient there, H_f its curvature. The wall's
    kinematics follow with no symmetry and no linearity assumption:

        mid-surface displacement  s(x)      = (u_up + u_lo)/2
        thickness change          delta_t(x) = u_up - u_lo

    so the positioning offset is s_mean=(a_up+a_lo)/2, the corrected
    tilt arctan|(g_up+g_lo)/2|, the mid-surface curvature (bowing)
    (H_up+H_lo)/2, the thickness gradient at the centroid g_up - g_lo and
    the thickness curvature (the mould bulge) H_up - H_lo. The linear
    model of earlier revisions is the special case H_f = 0; the fitted
    curvatures measure how far the data departs from it.

    Facets are first merged into physical faces (coplanar and
    vertex-connected panel polygons) and faces paired across the
    extrusion offset into walls, because the mesh polygonises the upper
    and lower surfaces differently around slits and bolt holes.

    Returns (pairs, d_pos, valid):
        pairs  {wall_index: {"idx_lo" (facet list), "idx_up", "c_mid",
                "u_ax", "v_ax", "n_ax", "a_up", "g_up", "H_up", "n_up",
                "a_lo", "g_lo", "H_lo", "n_lo", "s_mean", "s_grad",
                "s_curv", "tilt_pos_deg", "dt_mean", "dt_grad",
                "dt_grad_mag", "dt_curv", "face_symmetry_cos",
                "resid_rms", "order"}}
        d_pos  (N,) per-point positioning field, removed POINTWISE:
               the average of the point's own measured u and the
               opposite face's measured u interpolated at the same
               in-plane position -- the sampled mid-surface
               displacement. No fitted model enters this removal (the
               polynomial fits serve only the per-wall summary
               quantities and the bolt-hole thickness correction,
               where the hole rim carries no opposite-face samples).
               NaN where the opposite face has no nearby coverage.
        valid  (N,) bool mask of points with a finite d_pos
    """
    points = np.asarray(points, dtype=float)
    sd_values = np.asarray(sd_values, dtype=float)
    X = np.asarray(X, dtype=float)
    n_coef = {1: 3, 2: 6, 3: 10}[order]

    h_local, is_panel, phi_deg, normals = facet_thickness_reference(
        X, faces, h, side_wall_cos_thresh=side_wall_cos_thresh)
    centroids = np.array([X[list(f)].mean(axis=0) for f in faces])
    panel_idx = [int(i) for i in np.where(is_panel)[0]]

    # --- physical FACES: coplanar + vertex-connected panel facets merged
    # (the mesh cuts the upper and lower surfaces into different polygons
    # around slits, extensions and bolt holes, so polygons cannot be
    # paired one-to-one; planes can).
    n_unit = {}
    c_off = {}
    for k in panel_idx:
        n = normals[k] / np.linalg.norm(normals[k])
        if n[2] < 0:
            n = -n
        n_unit[k] = n
        c_off[k] = float(n @ centroids[k])
    parent = {k: k for k in panel_idx}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    vsets = {k: set(faces[k]) for k in panel_idx}
    for a_i, ka in enumerate(panel_idx):
        for kb in panel_idx[a_i + 1:]:
            if (n_unit[ka] @ n_unit[kb] > np.cos(np.radians(1.0))
                    and abs(c_off[ka] - c_off[kb]) < 0.5
                    and vsets[ka] & vsets[kb]):
                parent[find(ka)] = find(kb)
    groups = {}
    for k in panel_idx:
        groups.setdefault(find(k), []).append(k)
    faces_phys = []
    for members in groups.values():
        n = np.mean([n_unit[k] for k in members], axis=0)
        n /= np.linalg.norm(n)
        verts = sorted(set().union(*[vsets[k] for k in members]))
        faces_phys.append(dict(members=members, n=n, c=float(np.mean([c_off[k] for k in members])),
                               verts=verts, centroid=X[verts].mean(axis=0)))

    # --- WALLS: a lower face paired with the upper face offset by (0,0,h)
    pair_of = {}
    for a_i, fa in enumerate(faces_phys):
        for b_i, fb in enumerate(faces_phys):
            if a_i == b_i:
                continue
            if fa["n"] @ fb["n"] < np.cos(np.radians(1.0)):
                continue
            if abs((fb["c"] - fa["c"]) - h * fa["n"][2]) > 0.5:
                continue                      # not the face h above
            if np.linalg.norm((fb["centroid"] - fa["centroid"])[:2]) > 120.0:
                continue                      # coplanar but a different panel
            pair_of.setdefault(a_i, b_i)       # a lower, b upper
    face_of_facet = {k: g_i for g_i, g in enumerate(faces_phys) for k in g["members"]}

    _, _, tri = trimesh.proximity.closest_point(nominal_mesh, points)
    facet_ids = np.asarray(tri_face_id)[tri]
    group_ids = np.array([face_of_facet.get(int(k), -1) for k in facet_ids])

    d_pos = np.full(len(points), np.nan)
    valid = np.zeros(len(points), dtype=bool)
    pairs = {}
    for i_lo, i_up in pair_of.items():
        m_lo = group_ids == i_lo
        m_up = group_ids == i_up
        if m_lo.sum() < max(min_points, n_coef + 2) or \
           m_up.sum() < max(min_points, n_coef + 2):
            continue
        g_lo, g_up = faces_phys[i_lo], faces_phys[i_up]
        n_ax = g_lo["n"]
        first = list(faces[g_lo["members"][0]])
        u_ax = X[first[1]] - X[first[0]]
        u_ax = u_ax - (u_ax @ n_ax) * n_ax
        u_ax = u_ax / np.linalg.norm(u_ax)
        v_ax = np.cross(n_ax, u_ax)
        c_mid = 0.5 * (g_lo["centroid"] + g_up["centroid"])

        fits = {}
        ok = True
        # coverage guard: the points must SPAN the face (a face captured
        # only along one edge -- e.g. a flank the scanner half missed --
        # would otherwise give an ill-conditioned extrapolating fit)
        for g, mask in ((g_lo, m_lo), (g_up, m_up)):
            vrel = X[g["verts"]] - c_mid
            vuv = np.column_stack([vrel @ u_ax, vrel @ v_ax])
            prel = points[mask] - c_mid
            puv = np.column_stack([prel @ u_ax, prel @ v_ax])
            span_face = np.ptp(vuv, axis=0) + 1e-9
            span_pts = np.ptp(puv, axis=0)
            if np.any(span_pts / span_face < 0.4):
                ok = False
        if not ok:
            continue
        for lab, mask, sgn in (("up", m_up, +1.0), ("lo", m_lo, -1.0)):
            rel = points[mask] - c_mid
            uv = np.column_stack([rel @ u_ax, rel @ v_ax])
            uvals = sgn * sd_values[mask]
            A = _poly_design(uv, order)
            coef, *_ = np.linalg.lstsq(A, uvals, rcond=None)
            if not np.all(np.isfinite(coef)):
                ok = False
            H = np.zeros((2, 2))
            if order >= 2:
                H = np.array([[2 * coef[3], coef[4]], [coef[4], 2 * coef[5]]])
            fits[lab] = dict(a=float(coef[0]), g=coef[1:3].copy(), H=H,
                             coef=coef, n=int(mask.sum()), mask=mask, A=A,
                             u=uvals, uv=uv,
                             rms=float(np.sqrt(np.mean((uvals - A @ coef) ** 2))))
        if not ok:
            continue
        fu, fl = fits["up"], fits["lo"]
        s_grad = 0.5 * (fu["g"] + fl["g"])
        dt_grad = fu["g"] - fl["g"]
        den = np.linalg.norm(fu["g"]) * np.linalg.norm(fl["g"])
        sym_cos = float(np.dot(fu["g"], -fl["g"]) / den) if den > 1e-12 else np.nan
        pairs[i_lo] = {
            "idx_lo": list(g_lo["members"]), "idx_up": list(g_up["members"]),
            "c_mid": c_mid,
            "u_ax": u_ax, "v_ax": v_ax, "n_ax": n_ax, "order": order,
            "a_up": fu["a"], "g_up": fu["g"], "H_up": fu["H"], "n_up": fu["n"],
            "a_lo": fl["a"], "g_lo": fl["g"], "H_lo": fl["H"], "n_lo": fl["n"],
            "coef_up": fu["coef"], "coef_lo": fl["coef"],
            "s_mean": float(0.5 * (fu["a"] + fl["a"])), "s_grad": s_grad,
            "s_curv": 0.5 * (fu["H"] + fl["H"]),
            "tilt_pos_deg": float(np.degrees(np.arctan(np.linalg.norm(s_grad)))),
            "dt_mean": float(fu["a"] - fl["a"]), "dt_grad": dt_grad,
            "dt_grad_mag": float(np.linalg.norm(dt_grad)),
            "dt_curv": fu["H"] - fl["H"],
            "face_symmetry_cos": sym_cos,
            "resid_rms": float(np.sqrt(0.5 * (fu["rms"] ** 2 + fl["rms"] ** 2))),
        }
        # per-point positioning, removed POINTWISE: interpolate the
        # opposite face's measured u at the point's own (u, v) and
        # average -- the sampled mid-surface displacement. Linear
        # interpolation inside the opposite face's coverage, nearest
        # sample within `nearest_cap` at its edges, NaN beyond.
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import cKDTree
        nearest_cap = 10.0  # mm
        for lab, opp in (("up", "lo"), ("lo", "up")):
            f, fo = fits[lab], fits[opp]
            u_opp = LinearNDInterpolator(fo["uv"], fo["u"])(f["uv"])
            miss = ~np.isfinite(u_opp)
            if miss.any():
                dist, idx = cKDTree(fo["uv"]).query(f["uv"][miss])
                fill = np.full(int(miss.sum()), np.nan)
                near = dist < nearest_cap
                fill[near] = fo["u"][idx[near]]
                u_opp[miss] = fill
            dp = 0.5 * (f["u"] + u_opp)
            d_pos[f["mask"]] = dp
            valid[f["mask"]] = np.isfinite(dp)
    return pairs, d_pos, valid


# ── Paper Sec. 3.6 -- mid-surface deviation d_m from the two face fields ──

def s0_face_planes(mesh, min_nz=0.2, angle_deg=0.5, offset_tol=0.2):
    """The plane faces of S_0: its triangles grouped by plane. A triangle
    belongs to an upper face when its outward normal points up (n_z >
    min_nz), to a lower face when it points down (n_z < -min_nz); side faces
    (|n_z| <= min_nz) get no face. Two triangles share a face when they are on
    the same side, their upward normals differ by less than `angle_deg` and
    their planes n . x = c by less than `offset_tol` mm.

    Returns (face_of_triangle (T,) int, -1 on side faces; faces, a list of
    dicts n = upward unit normal, c = plane offset n . x, upper = bool)."""
    normals = np.asarray(mesh.face_normals)
    centers = np.asarray(mesh.triangles_center)
    cos_tol = np.cos(np.radians(angle_deg))
    face_of_triangle = np.full(len(normals), -1, dtype=np.int64)
    faces = []
    for t in range(len(normals)):
        nz = normals[t, 2]
        if abs(nz) <= min_nz:
            continue
        upper = bool(nz > 0)
        n_up = normals[t] if upper else -normals[t]
        c = float(n_up @ centers[t])
        found = -1
        for k, f in enumerate(faces):
            same_side = f["upper"] == upper
            parallel = f["n"] @ n_up > cos_tol
            same_plane = abs(f["c"] - c) < offset_tol
            if same_side and parallel and same_plane:
                found = k
                break
        if found < 0:
            faces.append({"n": n_up, "c": c, "upper": upper})
            found = len(faces) - 1
        face_of_triangle[t] = found
    return face_of_triangle, faces


def _opposite_faces(faces, h_values, angle_deg=0.5, offset_margin=0.5):
    """For every face of s0_face_planes, the faces on the other side of the
    same facet: parallel normal, and the plane of the upper one lies h_k n_z
    above the plane of the lower one for one of the extrusions h_k in
    `h_values` (h, and h - h_z on the tolerance facets), within
    `offset_margin` mm. Returns {face: [opposite faces]}."""
    cos_tol = np.cos(np.radians(angle_deg))
    opposite = {}
    for i, fi in enumerate(faces):
        opposite[i] = []
        for j, fj in enumerate(faces):
            if fi["upper"] == fj["upper"]:
                continue
            if fi["n"] @ fj["n"] < cos_tol:
                continue
            upper, lower = (fi, fj) if fi["upper"] else (fj, fi)
            gap = upper["c"] - lower["c"]
            for h_k in h_values:
                if abs(gap - h_k * lower["n"][2]) < offset_margin:
                    opposite[i].append(j)
                    break
    return opposite


def _plane_axes(n):
    """Two unit vectors u, v that span the plane with unit normal n."""
    e = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, e)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def mid_surface_deviation(points, d_face, triangle_ids, mesh, h_values, radius=5.0):
    """Displacement of the mid-surface, paper Sec. 3.6 (eq. dmid):
    d_m = (d_u + d_l) / 2 at every point of a face of S_0.

    points        aligned scan points (n, 3)
    d_face        deviation of every point from S_0 along the upward normal
                  of its face: d_u on an upper face, d_l on a lower face,
                  NaN on side faces
    triangle_ids  the triangle of S_0 (`mesh`) every point projects onto
    h_values      the extrusions h_k along z of S_0 (h and h - h_z)

    At every point of a face, the deviation of the opposite face of the same
    facet is interpolated linearly (Delaunay triangulation of the opposite
    points in the plane coordinates of the face), but only where an opposite
    point lies within `radius` mm in the plane; elsewhere d_m is NaN.

    Returns (d_m, d_opposite), both (n,)."""
    from scipy.interpolate import LinearNDInterpolator
    points = np.asarray(points, dtype=float)
    d_face = np.asarray(d_face, dtype=float)
    face_of_triangle, faces = s0_face_planes(mesh)
    opposite = _opposite_faces(faces, h_values)
    face_of_point = face_of_triangle[np.asarray(triangle_ids)]
    usable = (face_of_point >= 0) & np.isfinite(d_face)

    d_opposite = np.full(len(points), np.nan)
    for i, face in enumerate(faces):
        own = np.flatnonzero(usable & (face_of_point == i))
        if len(own) == 0 or not opposite[i]:
            continue
        other = np.flatnonzero(usable & np.isin(face_of_point, opposite[i]))
        if len(other) < 3:
            continue
        u, v = _plane_axes(face["n"])
        uv_own = np.column_stack([points[own] @ u, points[own] @ v])
        uv_other = np.column_stack([points[other] @ u, points[other] @ v])
        try:
            interpolated = LinearNDInterpolator(uv_other, d_face[other])(uv_own)
        except Exception:                    # Qhull fails on collinear points: no value
            continue
        nearest, _ = cKDTree(uv_other).query(uv_own)
        interpolated[nearest > radius] = np.nan
        d_opposite[own] = interpolated

    d_m = 0.5 * (d_face + d_opposite)
    return d_m, d_opposite
