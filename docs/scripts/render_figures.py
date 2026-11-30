"""High-quality renders of a stored FE run (pyvista/VTK, off screen): the crack opening as the WB-Workflow viewer draws it, and the
hexahedral mesh."""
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

# 1) crack opening as the WB-Workflow viewer draws it: one thin plate per cracked integration point, in the crack plane, its size
#    growing with the opening (up to 1.6 x its element share at the 98th percentile), 1 mm + twice the opening thick, coloured on the
#    red half of coolwarm (white is lost on the pale concrete); the mesh on top, the creases bold
import matplotlib
C = np.load(f"{sim}_rec_cracks.npz")
wc = C["w"][step].astype(float)
wall = C["w"][C["w"] > 0]
wmin, wmax = 0.05, float(np.sort(wall)[int(0.98 * (len(wall) - 1))])    # the colour range of the whole run, as in the viewer
j = np.where(wc >= wmin)[0]
n = C["normal"][j].astype(float)
ax = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
t1 = np.cross(n, ax); t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
t2 = np.cross(n, t1)
w = wc[j]
h = (0.5 * C["size"][j] * 1.6 * np.minimum(1.0, np.sqrt(w / wmax)))[:, None]
th = (0.5 * (1.0 + 2.0 * w))[:, None]
x0 = C["x0"][j].astype(float)
corner = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
P = np.stack([x0 + a * h * t1 + b * h * t2 + c * th * n for a, b, c in corner], 1).reshape(-1, 3)
FACES = [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
cells = np.array([[4, *[8 * q + v for v in f]] for q in range(len(j)) for f in FACES]).ravel()
plates = pv.PolyData(P, cells)
plates.point_data["w"] = np.repeat(w, 8)
red = matplotlib.colors.ListedColormap(matplotlib.colormaps["coolwarm"](np.linspace(0.62, 1.0, 256)))
p = plotter()
a = p.add_mesh(surf, color=(0.875, 0.89, 0.91), ambient=0.45, diffuse=0.6, specular=0.0)
a.mapper.SetResolveCoincidentTopologyToPolygonOffset()
p.add_mesh(lines(skin["mesh_edges"]), color=(0.08, 0.08, 0.10), line_width=3.0)   # as strong as the creases and cuts (user, 29 Nov 2026)
p.add_mesh(lines(skin["edges"]), color=(0.08, 0.08, 0.10), line_width=3.0)
p.add_mesh(plates, scalars="w", cmap=red, clim=(wmin, wmax), above_color=red(1.0), ambient=0.5, diffuse=0.6, specular=0.0,
           show_scalar_bar=True,
           scalar_bar_args=dict(title="crack opening w [mm]\n", vertical=True, position_x=0.87, position_y=0.22, height=0.55,
                                width=0.03, title_font_size=40, label_font_size=34, fmt="%.2f", color="black", n_labels=4))
camera(p)
save(p, f"{out}/crack_opening_wb10.png")
print("cracks drawn", len(j), f"(w >= {wmin} mm), colour range {wmin}-{wmax:.2f} mm, max {wc.max():.2f} mm")

# 2) mesh: light shaded surface, element edges, creases bold
p = plotter()
a = p.add_mesh(surf, color=(0.93, 0.93, 0.91), ambient=0.35, diffuse=0.7, specular=0.05)
a.mapper.SetResolveCoincidentTopologyToPolygonOffset()
p.add_mesh(lines(skin["mesh_edges"]), color=(0.35, 0.37, 0.42), line_width=1.2)
p.add_mesh(lines(skin["edges"]), color=(0.08, 0.08, 0.10), line_width=3.5)
camera(p)
save(p, f"{out}/hex_mesh_wb10.png")
print("step", step)
