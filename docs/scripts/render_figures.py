"""High-quality renders of a stored FE run (pyvista/VTK, off screen): the crack pattern alone, and the hexahedral mesh."""
import sys
import numpy as np
import pyvista as pv
from PIL import Image, ImageChops

sim, out, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
elev, azim = np.radians(30.0), np.radians(-55.0)
skin = np.load(f"{sim}_nl_skin.npz")
X, T = skin["nodes"], skin["tris"]
w = np.load(f"{sim}_nl_steps.npz")["w_cr"][step].astype(float)

surf = pv.PolyData(X, np.hstack([np.full((len(T), 1), 3), T]).ravel())
surf.point_data["w"] = w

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

# 1) cracks only: grey concrete, crack openings from 0.02 mm coloured (log scale), creases drawn thin
p = plotter()
a = p.add_mesh(surf, scalars="w", cmap="YlOrRd", clim=(0.05, 1.0), log_scale=True, below_color=(0.84, 0.84, 0.82),
               above_color=(0.40, 0.0, 0.05), smooth_shading=False, ambient=0.55, diffuse=0.5, specular=0.0,
               show_scalar_bar=True,
               scalar_bar_args=dict(title="crack opening [mm]\n", vertical=True, position_x=0.87, position_y=0.22, height=0.55,
                                    width=0.03, title_font_size=40, label_font_size=34, fmt="%.2f", color="black", n_labels=4))
a.mapper.SetResolveCoincidentTopologyToPolygonOffset()
p.add_mesh(lines(skin["edges"]), color=(0.25, 0.25, 0.27), line_width=2.5)
camera(p)
save(p, f"{out}/crack_pattern_wb10.png")

# 2) mesh: light shaded surface, element edges, creases bold
p = plotter()
a = p.add_mesh(surf, color=(0.93, 0.93, 0.91), ambient=0.35, diffuse=0.7, specular=0.05)
a.mapper.SetResolveCoincidentTopologyToPolygonOffset()
p.add_mesh(lines(skin["mesh_edges"]), color=(0.35, 0.37, 0.42), line_width=1.2)
p.add_mesh(lines(skin["edges"]), color=(0.08, 0.08, 0.10), line_width=3.5)
camera(p)
save(p, f"{out}/hex_mesh_wb10.png")
print("step", step, "max w_cr", round(w.max(), 3))
