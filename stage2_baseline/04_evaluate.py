"""Stage 2, step 4: is the U-Net actually better than trivial guesses?

Three predictors of the snow k scans ahead, scored on the validation cubes:
  copy     the future = the present. Sounds dumb, but most voxels don't change, so it is a strong baseline.
  smooth   blur the present and threshold it. Rounding off sharp features is roughly what metamorphism
           does, so this is a crude 'physics-flavoured' guess. Blur strength tuned on training cubes.
  unet     the trained network (probability > 0.5 = ice).

Scores (each tells you something different):
  voxel accuracy   % voxels right. Misleading here: ~90% of voxels are air that stays air.
  ice IoU          overlap of predicted ice with true ice. Much stricter.
  change recall    of the voxels that REALLY changed (air->ice or ice->air), % the method got right.
                   'copy' scores exactly 0 here by definition.
  ice-frac error   |predicted ice fraction - true ice fraction|
  SSA ratio        predicted SSA / true SSA. 1 = right amount of surface; <1 = too smooth/blobby.

    python stage2_baseline/04_evaluate.py DF_light_grad_10_3 --k 6
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from skimage import measure

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.dataset import scan_hours
from snowlib.models import UNet3D
from snowlib.torch_data import CubePairs

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--k", type=int, default=6)
p.add_argument("--n", type=int, default=64)
args = p.parse_args()
exp_dir = ROOT / "outputs" / "stage2" / args.name
run = exp_dir / f"run_k{args.k}"
data = exp_dir / f"patches_k{args.k}_n{args.n}.npz"
val = CubePairs(data, "val")
train = CubePairs(data, "train")


def surface_per_ice(v):
    """Surface area per ice voxel (∝ SSA). No padding, so only real interfaces inside the cube count."""
    if v.sum() == 0 or v.all():
        return np.nan
    verts, faces, _, _ = measure.marching_cubes(v.astype(np.float32), 0.5)
    return measure.mesh_surface_area(verts, faces) / v.sum()


def smooth(x, sigma):
    return ndimage.gaussian_filter(x.astype(np.float32), sigma) > 0.5


# --- tune the blur on 200 training cubes ----------------------------------------------------------
def iou(p, q):
    return (p & q).sum() / max((p | q).sum(), 1)


sub = np.random.default_rng(0).choice(len(train), 200, replace=False)
best_sigma = max([0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                 key=lambda s: np.mean([iou(smooth(train[i][0][0].numpy() > 0, s), train[i][1][0].numpy() > 0)
                                        for i in sub]))
print(f"best blur sigma on training cubes: {best_sigma}")

# --- run the U-Net on all validation cubes --------------------------------------------------------
ck = torch.load(run / "best.pt", map_location="cuda")
model = UNet3D().cuda().eval()
model.load_state_dict(ck["model"])
print(f"loaded U-Net from step {ck['step']}")

rows, examples = [], []
with torch.no_grad():
    for i in range(len(val)):
        x, y = val[i]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prob = torch.sigmoid(model(x[None].cuda()).float())[0, 0].cpu().numpy()
        x, y = x[0].numpy() > 0, y[0].numpy() > 0
        changed = x != y
        preds = {"copy": x, "smooth": smooth(x, best_sigma), "unet": prob > 0.5}
        sa_true = surface_per_ice(y)
        for m, pr in preds.items():
            rows.append({"i": i, "method": m,
                         "voxel_acc": (pr == y).mean(),
                         "ice_iou": iou(pr, y),
                         "change_recall": (pr[changed] == y[changed]).mean() if changed.any() else np.nan,
                         "ice_frac_err": abs(pr.mean() - y.mean()),
                         "ssa_ratio": surface_per_ice(pr) / sa_true})
        if i < 4:
            examples.append((x, y, prob, preds["smooth"]))

df = pd.DataFrame(rows)
df.to_csv(run / "eval_per_cube.csv", index=False)
summary = df.groupby("method")[["voxel_acc", "ice_iou", "change_recall", "ice_frac_err", "ssa_ratio"]].mean()
summary = summary.loc[["copy", "smooth", "unet"]]
summary.to_csv(run / "eval_summary.csv")
print(f"\nValidation, predicting {scan_hours(args.k)} h ahead ({len(val)} cubes of {args.n}³):")
print(summary.round(4).to_string())

# --- figure: middle slice of 4 validation cubes ----------------------------------------------------
c = args.n // 2
fig, ax = plt.subplots(len(examples), 5, figsize=(13, 2.7 * len(examples)))
titles = ["input (now)", f"truth (+{scan_hours(args.k)} h)", "U-Net probability", "U-Net > 0.5", "smooth baseline"]
for r, (x, y, prob, sm) in enumerate(examples):
    for j, img in enumerate([x[c], y[c], prob[c], prob[c] > 0.5, sm[c]]):
        ax[r, j].imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax[r, j].axis("off")
        if r == 0:
            ax[r, j].set_title(titles[j], fontsize=10)
fig.suptitle("middle slice of validation cubes (white = ice)", fontsize=11)
fig.tight_layout()
fig.savefig(run / "examples.png", dpi=110)
print(f"saved to {run}")
