"""Stage 5, step 3: AUTOREGRESSIVE ROLLOUT vs DIRECT prediction (README §14).

Two ways to forecast 96 h ahead with the same model:
  direct   one call with Δt = 96 h                     (what Stages 4-5 do)
  rollout  24 calls with Δt = 4 h, each fed the previous prediction (like a weather model stepping in time)
The model is most accurate at 4 h, so chaining could win; but every step adds a little error that the next step
never saw in training (it was only ever given REAL snow as input), so errors may pile up.

Test cubes: the t = 0 cubes of the held-out experiments (never seen in training), at locations that have a real
future for every horizon 4 / 12 / 24 / 48 / 96 h. Both the diffusion model and the U-Net are rolled out.

Outputs: outputs/stage5/rollout/{per_cube.csv, summary.csv, rollout_vs_direct.png, examples.png}

    python stage5_research/03_rollout.py --per_exp 12          (~3-4 h, full 1000-step sampler)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.conditional import CondDiffusion, CondUNet
from snowlib.alignment import track_z
from snowlib.dataset import Experiment, open_experiment
from snowlib.metrics import surface_per_ice_voxel
from snowlib.splits import is_heldout
from snowlib.torch_data import CondPairs

p = argparse.ArgumentParser()
p.add_argument("--diffusion_run", default="outputs/stage4/diffusion_v2_long")
p.add_argument("--unet_run", default="outputs/stage4/unet_v2")
p.add_argument("--guidance", type=float, default=2.0)
p.add_argument("--holdout", default="-8")
p.add_argument("--per_exp", type=int, default=12, help="t=0 locations per held-out experiment")
p.add_argument("--batch", type=int, default=16, help="cubes per sampler call (CFG doubles it)")
p.add_argument("--quick", action="store_true", help="smoke test: 2 cubes, 5-step DDIM, 2 rollout steps")
p.add_argument("--out", default=str(ROOT / "outputs/stage5/rollout"))
args = p.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
KS = [1, 3, 6, 12, 24]                                  # scans ahead = 4 / 12 / 24 / 48 / 96 h

held = [s for s in sorted((ROOT / "outputs/stage4/pairs").glob("*.npz")) if is_heldout(s.stem, args.holdout)]
ds = CondPairs(held, "all")
rng = np.random.default_rng(0)
# the pair files draw a new random location per horizon, so the real futures are cut straight from the scans:
# start from the t = 0 / 96 h pair locations (their settling track stays inside the sample for 96 h) and follow
# the same snow down with the measured settling, exactly as 01_make_pairs.py does
N = ds.n
cases = []                                              # (name, x0 tensor index, {k: real future cube})
for name in np.unique(ds.names):
    al = np.load(ROOT / f"outputs/stage4/alignment/{name}.npz")
    if not al["valid"][: max(KS) + 1].all():
        print(f"skip {name}: invalid scan in the first 96 h"); continue
    vol = open_experiment(name)
    cand = np.where((ds.names == name) & (ds.meta[:, 0] == 0) & (ds.meta[:, 1] == max(KS)))[0]
    for i in rng.permutation(cand)[: (1 if args.quick else args.per_exp)]:
        _, _, z0, y0, x0, _ = (int(v) for v in ds.meta[i])
        fut = {}
        for k in KS:
            zt = int(round(track_z(z0, 0, k, al["z_centres"], al["shifts"])))
            fut[k] = np.asarray(vol[k, zt:zt + N, y0:y0 + N, x0:x0 + N]) > 0
        cases.append((name, i, fut))
print(f"{len(cases)} test cubes from {sorted(set(c[0] for c in cases))}", flush=True)

diff = CondDiffusion(ROOT / args.diffusion_run / "best.pt", guidance=args.guidance)
unet = CondUNet(ROOT / args.unet_run / "best.pt")
steps = 5 if args.quick else 0
n_roll = 2 if args.quick else max(KS)


def cond(name, k):
    return torch.from_numpy(Experiment.from_name(name).cond_vector(4.0 * k))


rows, examples = [], {}
bs = 2 if args.quick else args.batch
for b in range(0, len(cases), bs):
    cb = cases[b:b + bs]
    x0 = torch.stack([ds[c[1]][0] for c in cb])                             # the real t = 0 cubes
    truth = {k: np.stack([c[2][k] for c in cb]) for k in KS}
    preds = {}
    # ---- direct: one call per horizon
    for k in KS:
        ck = torch.stack([cond(c[0], k) for c in cb])
        preds[("diffusion", "direct", k)] = diff.sample(x0, ck, n=1, steps=steps).cpu().numpy()
        preds[("unet", "direct", k)] = (unet.prob(x0, ck) > 0.5).cpu().numpy()
    # ---- rollout: 4 h steps, each fed the previous prediction
    c1 = torch.stack([cond(c[0], 1) for c in cb])
    cur_d, cur_u = x0.clone(), x0.clone()
    for s in range(1, n_roll + 1):
        cur_d = diff.sample(cur_d, c1, n=1, steps=steps).float().cpu()[:, None]
        cur_u = (unet.prob(cur_u, c1) > 0.5).float().cpu()[:, None]
        if s in KS:
            preds[("diffusion", "rollout", s)] = cur_d[:, 0].numpy() > 0
            preds[("unet", "rollout", s)] = cur_u[:, 0].numpy() > 0
        print(f"  batch {b // bs + 1}: rollout step {s}/{n_roll}", flush=True)
    for j, (name, _, _) in enumerate(cb):
        xi = x0[j, 0].numpy() > 0
        for k in KS:
            yi = truth[k][j]
            changed = xi != yi
            cands = {("copy", "-"): xi}
            cands.update({(m, how): preds[(m, how, k)][j] for (m, how, kk) in preds if kk == k})
            for (m, how), pr in cands.items():
                rows.append({"experiment": name, "case": b + j, "dt_h": 4 * k, "method": m, "how": how,
                             "ice_iou": (pr & yi).sum() / max((pr | yi).sum(), 1),
                             "change_recall": (pr[changed] == yi[changed]).mean() if changed.any() else np.nan,
                             "ice_frac_err": abs(pr.mean() - yi.mean()),
                             "ssa_ratio": surface_per_ice_voxel(pr) / surface_per_ice_voxel(yi)})
            if j == 0 and b == 0:
                examples[k] = (xi, yi, {key: v for key, v in cands.items()})
    print(f"{min(b + bs, len(cases))}/{len(cases)} cubes done", flush=True)

df = pd.DataFrame(rows)
df["label"] = df.method + np.where(df.how == "-", "", " " + df.how)
df.to_csv(out / "per_cube.csv", index=False)
df["ssa_abs_err"] = (df.ssa_ratio - 1).abs()
cols = ["ice_iou", "change_recall", "ice_frac_err", "ssa_ratio", "ssa_abs_err"]
summ = df.groupby(["dt_h", "label"])[cols].mean()
summ.to_csv(out / "summary.csv")
print("\n", summ.round(3).to_string())
json.dump({"diffusion_run": args.diffusion_run, "unet_run": args.unet_run, "guidance": args.guidance,
           "holdout": args.holdout, "n_cubes": len(cases)}, open(out / "settings.json", "w"), indent=1)

fig, ax = plt.subplots(1, 4, figsize=(18, 4))
style = {"copy": ("k", "-"), "diffusion direct": ("C2", "-"), "diffusion rollout": ("C2", "--"),
         "unet direct": ("C1", "-"), "unet rollout": ("C1", "--")}
for j, (col, lab) in enumerate([("ice_iou", "ice IoU ↑"), ("change_recall", "change recall ↑"),
                                ("ice_frac_err", "ice-fraction error ↓"), ("ssa_ratio", "SSA ratio (1 = right)")]):
    for lb, (c, ls) in style.items():
        g = df[df.label == lb].groupby("dt_h")[col].mean()
        ax[j].plot(g.index, g.values, color=c, ls=ls, marker="o", label=lb)
    if col == "ssa_ratio":
        ax[j].axhline(1, color="grey", lw=0.8)
    ax[j].set_xscale("log"); ax[j].set_xticks([4, 12, 24, 48, 96], ["4", "12", "24", "48", "96"])
    ax[j].set_xlabel("horizon (h)"); ax[j].set_title(lab, fontsize=10)
ax[0].legend(fontsize=8)
fig.suptitle("rollout (chained 4 h steps, dashed) vs direct prediction (solid), held-out cubes", fontsize=11)
fig.tight_layout(); fig.savefig(out / "rollout_vs_direct.png", dpi=110); plt.close(fig)

if examples:
    heads = ["now", "real future", "diffusion direct", "diffusion rollout", "U-Net direct", "U-Net rollout"]
    ks = sorted(examples)
    fig, ax = plt.subplots(len(ks), 6, figsize=(13, 2.2 * len(ks)), squeeze=False)
    for r, k in enumerate(ks):
        xi, yi, cands = examples[k]
        imgs = [xi, yi] + [cands.get(key) for key in (("diffusion", "direct"), ("diffusion", "rollout"),
                                                      ("unet", "direct"), ("unet", "rollout"))]
        for q, im in enumerate(imgs):
            if im is not None:
                ax[r, q].imshow(im[im.shape[0] // 2], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax[r, q].axis("off")
            if r == 0:
                ax[r, q].set_title(heads[q], fontsize=9)
        ax[r, 0].text(-8, 32, f"+{4 * k} h", rotation=90, va="center")
    fig.tight_layout(); fig.savefig(out / "examples.png", dpi=100); plt.close(fig)
print(f"saved to {out}")
