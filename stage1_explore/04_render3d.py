"""Step 4: a real 3D view. Builds the ice surface (marching cubes) of a small cube and renders it.

Writes outputs/stage1/<experiment>/render3d.png (start vs. end of the experiment)

    python stage1_explore/04_render3d.py DF_light_grad_10_3
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.dataset import VOXEL_UM, available_experiments, center_crop, open_experiment, scan_hours

N = 160                                   # cube edge in voxels (1.36 mm); bigger = slow to draw
name = sys.argv[1] if len(sys.argv) > 1 else available_experiments()[0]
out = ROOT / "outputs" / "stage1" / name
out.mkdir(parents=True, exist_ok=True)
a = open_experiment(name)
T = a.shape[0]
crop = center_crop(N, a.shape[1:])

fig = plt.figure(figsize=(13, 6.5))
for i, t in enumerate([0, T - 1]):
    vol = a[(t,) + crop].astype(np.float32)
    verts, faces, normals, _ = measure.marching_cubes(np.pad(vol, 1), 0.5)
    # simple lighting: shade each triangle by how much its normal faces the light
    light = np.array([0.5, 0.3, 0.8]) / np.linalg.norm([0.5, 0.3, 0.8])
    shade = 0.35 + 0.65 * np.clip(normals[faces].mean(1) @ light, 0, 1)
    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
    mesh = Poly3DCollection(verts[faces][:, :, ::-1], linewidths=0)   # (x, y, z) order for plotting
    mesh.set_facecolor(np.c_[0.55 * shade, 0.75 * shade, shade])
    ax.add_collection3d(mesh)
    for setlim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setlim(0, N + 2)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=22, azim=35)
    ax.set_title(f"{scan_hours(t)} h  ({len(faces):,} triangles)")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
fig.suptitle(f"{name}: ice surface in a {N * VOXEL_UM / 1000:.2f} mm cube", fontsize=11)
fig.tight_layout()
fig.savefig(out / "render3d.png", dpi=120)
print(f"saved {out / 'render3d.png'}")
