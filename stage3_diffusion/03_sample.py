"""Stage 3, step 3: generate NEW snow from pure noise, and check it looks like real snow.

Outputs in outputs/stage3/ddpm_uncond/:
  reverse_process.png   noise -> snow: the model's current guess of the clean cube at several steps
  gallery.png           middle slices: generated cubes vs. real validation cubes (can you tell them apart?)
  statistics.png        histograms over many cubes: ice fraction, surface per ice voxel (∝ SSA), # pieces
  render3d_generated.png  3D view of one generated cube
  samples.npz           the generated cubes (bool)

How do we judge GENERATED snow? There is no 'right answer' cube to compare to, so we compare
DISTRIBUTIONS: if the model learned real snow, its cubes should have the same spread of ice fraction,
surface area and number of grains as real cubes. Plus a memorisation check: the closest training cube to each
generated cube should NOT be a near-copy.

    python stage3_diffusion/03_sample.py --n 64      (~5 min)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from scipy import ndimage
from skimage import measure

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.diffusion import Diffusion
from snowlib.models import DenoiserUNet3D
from snowlib.torch_data import Cubes

p = argparse.ArgumentParser()
p.add_argument("--run", default=str(ROOT / "outputs/stage3/ddpm_uncond_v"))
p.add_argument("--data", default=str(ROOT / "outputs/stage2/DF_light_grad_10_3/patches_k6_n64.npz"))
p.add_argument("--n", type=int, default=64)
p.add_argument("--batch", type=int, default=16)
args = p.parse_args()
run = Path(args.run)

ck = torch.load(run / "last.pt", map_location="cuda")
model = DenoiserUNet3D().cuda().eval()
model.load_state_dict(ck["ema"])
print(f"EMA weights from step {ck['step']}")
pred = ck["args"].get("pred", "eps")          # runs made before --pred existed used eps
diff = Diffusion(T=1000, schedule="cosine", pred=pred)
print(f"model predicts: {pred}")
N = 64
SNAPS = (999, 900, 700, 500, 300, 150, 50, 0)

torch.manual_seed(123)
gen, snaps = [], None
for b in range(0, args.n, args.batch):
    x, saved = diff.sample(model, (min(args.batch, args.n - b), 1, N, N, N), snapshots=SNAPS if b == 0 else ())
    gen.append((x > 0).cpu().numpy()[:, 0])
    snaps = snaps or saved
    print(f"  generated {b + len(x)}/{args.n}", flush=True)
gen = np.concatenate(gen)
np.savez_compressed(run / "samples.npz", samples=gen)

val = Cubes(args.data, "val")
rng = np.random.default_rng(0)
real = np.stack([val[int(i)][0].numpy() > 0 for i in rng.choice(len(val), 256, replace=False)])

# --- 1. reverse process ----------------------------------------------------------------------------
c = N // 2
fig, ax = plt.subplots(2, len(SNAPS), figsize=(2 * len(SNAPS), 4.4))
for r in range(2):
    for j, t in enumerate(SNAPS):
        ax[r, j].imshow(snaps[t][r, 0, c], cmap="gray", vmin=-1, vmax=1); ax[r, j].axis("off")
        if r == 0:
            ax[r, j].set_title(f"t = {t}", fontsize=9)
fig.suptitle("reverse diffusion: the model's guess of the clean cube while removing noise (pure noise at t=999)",
             fontsize=10)
fig.tight_layout(); fig.savefig(run / "reverse_process.png", dpi=110); plt.close(fig)

# --- 2. gallery ----------------------------------------------------------------------------------
G = min(8, len(gen))
fig, ax = plt.subplots(2, G, figsize=(2 * G, 4.4), squeeze=False)
for j in range(G):
    ax[0, j].imshow(gen[j, c], cmap="gray"); ax[0, j].axis("off")
    ax[1, j].imshow(real[j, c], cmap="gray"); ax[1, j].axis("off")
ax[0, 0].set_title("GENERATED (from noise) →", fontsize=10, loc="left")
ax[1, 0].set_title("REAL (validation snow) →", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(run / "gallery.png", dpi=110); plt.close(fig)


# --- 3. statistics ---------------------------------------------------------------------------------
def stats(v):
    if v.sum() == 0:
        return np.nan, np.nan, 0
    verts, faces, _, _ = measure.marching_cubes(v.astype(np.float32), 0.5)
    return v.mean(), measure.mesh_surface_area(verts, faces) / v.sum(), ndimage.label(v)[1]


S_gen, S_real = np.array([stats(v) for v in gen]), np.array([stats(v) for v in real])
names = ["ice fraction", "surface per ice voxel (∝ SSA)", "separate ice pieces"]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for j in range(3):
    lo, hi = np.nanmin(np.r_[S_gen[:, j], S_real[:, j]]), np.nanmax(np.r_[S_gen[:, j], S_real[:, j]])
    bins = np.linspace(lo, hi, 25)
    ax[j].hist(S_real[:, j], bins, alpha=0.6, density=True, label=f"real (n={len(real)})")
    ax[j].hist(S_gen[:, j], bins, alpha=0.6, density=True, label=f"generated (n={len(gen)})")
    ax[j].set_title(names[j], fontsize=10); ax[j].legend(fontsize=8)
fig.tight_layout(); fig.savefig(run / "statistics.png", dpi=110); plt.close(fig)
print("\n                         real (mean ± sd)       generated (mean ± sd)")
for j, nm in enumerate(names):
    print(f"  {nm:30s} {np.nanmean(S_real[:, j]):8.3f} ± {np.nanstd(S_real[:, j]):6.3f}    "
          f"{np.nanmean(S_gen[:, j]):8.3f} ± {np.nanstd(S_gen[:, j]):6.3f}")

# --- 4. memorisation check -------------------------------------------------------------------------
train = Cubes(args.data, "train")
tr_idx = rng.choice(len(train), 4000, replace=False)
tr = torch.stack([train[int(i)][0] > 0 for i in tr_idx]).cuda()               # (4000, N, N, N) bool
g = torch.from_numpy(gen).cuda()
best = []
for v in g:
    inter = (tr & v).flatten(1).sum(1).float()
    union = (tr | v).flatten(1).sum(1).float()
    best.append((inter / union).max().item())
r = torch.from_numpy(real[:len(gen)]).cuda()
best_real = []
for v in r:
    inter = (tr & v).flatten(1).sum(1).float(); union = (tr | v).flatten(1).sum(1).float()
    best_real.append((inter / union).max().item())
print(f"\nmemorisation check: highest IoU between a cube and any of 4000 training cubes")
print(f"  generated cubes: mean {np.mean(best):.3f}, max {np.max(best):.3f}")
print(f"  real val cubes:  mean {np.mean(best_real):.3f}, max {np.max(best_real):.3f}   (reference: never seen in training)")
print("  similar numbers = the model makes new snow, not copies (a copy would score ~1.0)")

# --- 5. 3D render of one generated cube ------------------------------------------------------------
verts, faces, normals, _ = measure.marching_cubes(np.pad(gen[0].astype(np.float32), 1), 0.5)
light = np.array([0.5, 0.3, 0.8]) / np.linalg.norm([0.5, 0.3, 0.8])
shade = 0.35 + 0.65 * np.clip(normals[faces].mean(1) @ light, 0, 1)
fig = plt.figure(figsize=(6.5, 6.5)); ax = fig.add_subplot(projection="3d")
mesh = Poly3DCollection(verts[faces][:, :, ::-1], linewidths=0)
mesh.set_facecolor(np.c_[0.55 * shade, 0.75 * shade, shade]); ax.add_collection3d(mesh)
for setlim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
    setlim(0, N + 2)
ax.set_box_aspect((1, 1, 1)); ax.view_init(22, 35); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
ax.set_title("a generated 64³ snow cube (0.54 mm), made from pure noise")
fig.tight_layout(); fig.savefig(run / "render3d_generated.png", dpi=120)
print(f"saved to {run}")
