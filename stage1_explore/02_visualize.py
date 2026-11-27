"""Step 2: SEE the ice and air, and how it changes every 4 hours.

Makes, in outputs/stage1/<experiment>/:
  slices_over_time.png  horizontal (top view) and vertical (side view) cuts at 6 moments
  zoom_over_time.png    a small zoomed window -- individual grains are visible here
  change_maps.png       what changed between consecutive scans (green = ice appeared, red = ice vanished)
  zoom_timelapse.gif    the zoomed window as an animation through all 42 scans

    python stage1_explore/02_visualize.py DF_light_grad_10_3
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.dataset import Experiment, VOXEL_UM, available_experiments, open_experiment, scan_hours

name = sys.argv[1] if len(sys.argv) > 1 else available_experiments()[0]
out = ROOT / "outputs" / "stage1" / name
out.mkdir(parents=True, exist_ok=True)
a = open_experiment(name)
T, Z, Y, X = a.shape
zc, yc = Z // 2, Y // 2
times = np.linspace(0, T - 1, 6).astype(int)
title = Experiment.from_name(name).describe()

# --- 1. full slices: top view (z fixed) and side view (y fixed) ---------------------------------
fig, ax = plt.subplots(2, len(times), figsize=(3.2 * len(times), 6.2))
for j, t in enumerate(times):
    ax[0, j].imshow(a[t, zc], cmap="gray", interpolation="nearest")
    ax[0, j].set_title(f"{scan_hours(t)} h")
    # origin="lower" so z=0 (the bottom of the sample, found from settling) is drawn at the bottom
    ax[1, j].imshow(a[t, :, yc, :], cmap="gray", interpolation="nearest", origin="lower")
ax[0, 0].set_ylabel(f"top view\n(horizontal cut, z = {zc})")
ax[1, 0].set_ylabel(f"side view\n(vertical cut, y = {yc})\nbottom ↓  top ↑")
for x in ax.flat:
    x.set_xticks([]); x.set_yticks([])
fig.suptitle(f"{title}\nwhite = ice, black = air; each image {X * VOXEL_UM / 1000:.1f} mm wide", fontsize=10)
fig.tight_layout()
fig.savefig(out / "slices_over_time.png", dpi=110)
plt.close(fig)

# --- 2. zoom: 300 x 300 voxels = 2.55 mm, so grains are big enough to follow by eye -------------
W = 300
win = (slice(yc - W // 2, yc + W // 2), slice(X // 2 - W // 2, X // 2 + W // 2))
zoom = np.stack([a[t, zc][win] for t in range(T)]).astype(bool)   # (T, W, W), small
fig, ax = plt.subplots(1, len(times), figsize=(3 * len(times), 3.3))
for j, t in enumerate(times):
    ax[j].imshow(zoom[t], cmap="gray", interpolation="nearest")
    ax[j].set_title(f"{scan_hours(t)} h"); ax[j].axis("off")
fig.suptitle(f"zoom: {W * VOXEL_UM / 1000:.2f} mm window, centre of the sample", fontsize=10)
fig.tight_layout()
fig.savefig(out / "zoom_over_time.png", dpi=110)
plt.close(fig)

# --- 3. change maps between consecutive scans ---------------------------------------------------
def change_rgb(prev, curr):
    img = np.zeros(prev.shape + (3,), np.uint8)
    img[prev & curr] = (200, 200, 200)        # stayed ice
    img[~prev & curr] = (40, 220, 40)         # new ice  (vapour deposited)
    img[prev & ~curr] = (230, 40, 40)         # lost ice (sublimated)
    return img

pairs = [(t, t + 1) for t in times[:-1]]
fig, ax = plt.subplots(1, len(pairs), figsize=(3 * len(pairs), 3.5))
for j, (t0, t1) in enumerate(pairs):
    ax[j].imshow(change_rgb(zoom[t0], zoom[t1]), interpolation="nearest")
    ax[j].set_title(f"{scan_hours(t0)} → {scan_hours(t1)} h"); ax[j].axis("off")
fig.suptitle("one 4-hour step: grey = stayed ice, green = ice appeared, red = ice vanished", fontsize=10)
fig.tight_layout()
fig.savefig(out / "change_maps.png", dpi=110)
plt.close(fig)

# --- 4. timelapse gif of the zoom window --------------------------------------------------------
from PIL import Image, ImageDraw
frames = []
for t in range(T):
    im = Image.fromarray(zoom[t].astype(np.uint8) * 255).resize((2 * W, 2 * W), Image.NEAREST)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 70, 16], fill=0)
    d.text((4, 3), f"{scan_hours(t)} h", fill=255)
    frames.append(np.asarray(im))
imageio.mimsave(out / "zoom_timelapse.gif", frames, duration=0.25, loop=0)
print(f"saved figures to {out}")
