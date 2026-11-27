"""Stage 4, step 3: does the conditional diffusion model actually LISTEN to the conditions?

Take the same real snow cubes (validation side, first scan) and ask the model for their future under different
conditions. If it learned physics-like behaviour:
  - longer Δt          -> less surface (SSA keeps dropping)
  - warmer temperature -> faster rounding (less surface at the same Δt)
  - the same input sampled twice gives two different, equally plausible futures

Writes outputs/stage4/demo_conditions.png and demo_samples.png

    python stage4_conditional/03_demo.py --holdout -8
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.dataset import Experiment
from snowlib.diffusion import Diffusion, to_signed
from snowlib.metrics import surface_per_ice_voxel
from snowlib.models import DenoiserUNet3D
from snowlib.torch_data import CondPairs

p = argparse.ArgumentParser()
p.add_argument("--holdout", type=int, default=-8)
p.add_argument("--source", default="DF_light_iso_3", help="experiment whose first-scan cubes are used")
p.add_argument("--n", type=int, default=24)
p.add_argument("--ddim_steps", type=int, default=0, help="0 = full 1000-step DDPM")
args = p.parse_args()
out = ROOT / "outputs/stage4"

ck = torch.load(out / f"diffusion_holdout{args.holdout}/best.pt", map_location="cuda")
model = DenoiserUNet3D(in_ch=2, cond_dim=3, ch=tuple(int(c) for c in ck["args"]["ch"].split(","))).cuda().eval()
model.load_state_dict(ck["ema"])
diff = Diffusion(pred="v")

ds = CondPairs([out / "pairs" / f"{args.source}.npz"], "val")
idx = np.where(ds.meta[:, 0] == 0)[0]
idx = idx[np.unique(ds.meta[idx, 2:5], axis=0, return_index=True)[1]][: args.n]   # distinct cubes
x = torch.stack([ds[i][0] for i in idx]).cuda()
xs = to_signed(x)
start_surface = np.nanmean([surface_per_ice_voxel(v[0].cpu().numpy() > 0) for v in x])


def generate(temp_C, grad, dt_h, seed=0):
    c = torch.from_numpy(Experiment("x", "DF", "light", grad, temp_C).cond_vector(dt_h)).cuda().repeat(len(x), 1)
    torch.manual_seed(seed)
    den = lambda xt, t: model(torch.cat([xt, xs], 1), t, c)
    x_ = diff.sample_fast(den, xs.shape, steps=args.ddim_steps) if args.ddim_steps else diff.sample(den, xs.shape)[0]
    return (x_ > 0)[:, 0].cpu().numpy()


DTS = [4, 12, 24, 48, 96]
settings = [(-3, 0), (-17, 0), (-3, 100), (-17, 100)]
res = {}
for temp, grad in settings:
    res[(temp, grad)] = [np.nanmean([surface_per_ice_voxel(v) for v in generate(temp, grad, dt)]) for dt in DTS]
    print(f"T={temp:4d} °C, grad={grad:3d} K/m: surface per ice voxel vs Δt {np.round(res[(temp, grad)], 3)}",
          flush=True)

fig, ax = plt.subplots(figsize=(7, 4.5))
for (temp, grad), v in res.items():
    ax.plot([0] + DTS, [start_surface] + v, "o-" if grad == 0 else "s--",
            color="tab:red" if temp == -3 else "tab:blue", label=f"{temp} °C, {grad} K/m")
ax.set_xlabel("requested prediction time Δt (h)"); ax.set_ylabel("surface per ice voxel (∝ SSA)")
ax.set_title(f"same {len(x)} starting cubes ({args.source}, 0 h), different requested conditions", fontsize=10)
ax.legend(); fig.tight_layout(); fig.savefig(out / "demo_conditions.png", dpi=110); plt.close(fig)

# several samples of the same future
c = x.shape[-1] // 2
samples = [generate(-3, 10, 96, seed=s) for s in range(4)]
fig, ax = plt.subplots(3, 5, figsize=(12, 7.5))
for r in range(3):
    ax[r, 0].imshow(x[r, 0, c].cpu(), cmap="gray"); ax[r, 0].set_title("now" if r == 0 else "")
    for s in range(4):
        ax[r, s + 1].imshow(samples[s][r, c], cmap="gray")
        if r == 0:
            ax[r, s + 1].set_title(f"+96 h, sample {s + 1}")
for a in ax.flat:
    a.axis("off")
fig.suptitle("one input, four futures (−3 °C, 10 K/m): the model expresses uncertainty by varying details",
             fontsize=10)
fig.tight_layout(); fig.savefig(out / "demo_samples.png", dpi=110)
print(f"saved to {out}")
