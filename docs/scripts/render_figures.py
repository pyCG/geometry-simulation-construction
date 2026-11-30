"""High-quality renders of a stored FE run (pyvista/VTK, off screen): the crack opening (black traces on the concrete, no colour
map) and the hexahedral mesh."""
import sys
import numpy as np
import pyvista as pv
from PIL import Image, ImageChops

sim, out, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
elev, azim = np.radians(30.0), np.radians(-55.0)
skin = np.load(f"{sim}_nl_skin.npz")
X, T = skin["nodes"], skin["tris"]

surf = pv.PolyData(X, np.hstack([np.full((len(T), 1), 3), T]).ravel())

def lines(E):
    return pv.PolyData(X, lines=np.hstack([np.full((len(E), 1), 2), E]).ravel())

def plotter():
    p = pv.Plotter(off_screen=True, window_size=(3200, 2200), lighting="none")
    p.set_background("white")
    p.add_light(pv.Light(light_type="headlight", intensity=0.55))
    p.add_light(pv.Light(position=(-1.0, -1.6, 2.2), focal_point=(0, 0, 0), light_type="camera light", intensity=0.55))
    return p

def camera(p):
    c = X.mean(0)
    r = np.linalg.norm(X.max(0) - X.min(0))
    d = np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
    p.camera_position = [tuple(c + 2.4 * r * d), tuple(c), (0, 0, 1)]
    p.camera.view_angle = 22
    p.enable_anti_aliasing("ssaa")

def save(p, path):
    img = Image.fromarray(p.screenshot(return_img=True))
    p.close()
    bg = Image.new(img.mode, img.size, (255, 255, 255))
    box = ImageChops.difference(img, bg).getbbox()
    m = 40
    img.crop((max(box[0] - m, 0), max(box[1] - m, 0), min(box[2] + m, img.width), min(box[3] + m, img.height))).save(path, optimize=True)

# 1) crack opening as the cracks look on the module (no colour map): plain grey concrete, each open crack drawn as its trace
#     on the surface (the line where the crack plane cuts the surface, as the ATENA post-processor draws it), wider when it opens more
C = np.load(f"{sim}_rec_cracks.npz")
wc = C["w"][step].astype(float)
from scipy.spatial import cKDTree
fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
vn = np.zeros_like(X, dtype=float)
for k in range(3):
    np.add.at(vn, T[:, k], fn)
vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
_, jn = cKDTree(X).query(C["x0"])
sn = vn[jn]
t = np.cross(C["normal"], sn)
L = np.linalg.norm(t, axis=1, keepdims=True)
keep = (L[:, 0] > 0.2)                                   # a crack plane parallel to the surface leaves no trace on it
t = t / np.maximum(L, 1e-12)
p0 = X[jn] + 1.0 * sn                                    # on the surface, lifted a little out of it
p = plotter()
a = p.add_mesh(surf, color=(0.90, 0.90, 0.88), ambient=0.80, diffuse=0.25, specular=0.0)   # nearly flat light concrete: every face as light
a.mapper.SetResolveCoincidentTopologyToPolygonOffset()                                         # as the next, so no crack is lost in a shadow
p.add_mesh(lines(skin["edges"]), color=(0.50, 0.50, 0.52), line_width=2.0)
ps = np.unique(X[jn[keep & (wc >= 0.1)]].astype(float), axis=0)
d, _ = cKDTree(ps).query(ps, k=2)
hl = 0.6 * np.median(d[:, 1])                            # half a trace: a little over half the spacing of the cracked points on the surface
for lo, hi, lw in [(0.1, 0.3, 2.5), (0.3, 1.0, 4.5), (1.0, np.inf, 7.0)]:
    j = np.where(keep & (wc >= lo) & (wc < hi))[0]
    if not len(j):
        continue
    h = hl * t[j]
    P = np.vstack([p0[j] - h, p0[j] + h])
    E = np.column_stack([np.arange(len(j)), len(j) + np.arange(len(j))])
    p.add_mesh(pv.PolyData(P, lines=np.hstack([np.full((len(E), 1), 2), E]).ravel()), color="black", line_width=lw)
camera(p)
save(p, f"{out}/crack_opening_wb10.png")
print("cracks drawn", int((keep & (wc >= 0.1)).sum()), "of", int((wc >= 0.1).sum()), "open >= 0.1 mm; trace", round(2 * hl, 1), "mm")

# 2) mesh: light shaded surface, element edges, creases bold
p = plotter()
a = p.add_mesh(surf, color=(0.93, 0.93, 0.91), ambient=0.35, diffuse=0.7, specular=0.05)
a.mapper.SetResolveCoincidentTopologyToPolygonOffset()
p.add_mesh(lines(skin["mesh_edges"]), color=(0.35, 0.37, 0.42), line_width=1.2)
p.add_mesh(lines(skin["edges"]), color=(0.08, 0.08, 0.10), line_width=3.5)
camera(p)
save(p, f"{out}/hex_mesh_wb10.png")
print("step", step, "max crack opening", round(wc.max(), 3), "mm")
