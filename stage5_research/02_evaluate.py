"""Stage 5, step 2: the research experiment. Predict the HELD-OUT condition (-8 °C, never seen in training) and
compare four predictors against the real scans:

  copy       nothing changes
  physics    curvature-driven coarsening, rate from an Arrhenius law fitted on the training experiments
  unet       conditional U-Net (deterministic, one blurry 'average' answer, thresholded at 0.5)
  diffusion  conditional DDPM (one sharp sample; we also draw an ensemble of samples to see uncertainty)

Two test sets:
  held-out   cubes from the -8 °C experiments (unseen conditions AND unseen snow)
  in-dist    validation side of the training experiments (seen conditions, unseen snow) -> generalisation gap

Metrics per cube (see Stage 2): ice IoU, change recall, ice-fraction error, SSA ratio (surface per ice voxel,
pred / truth). Plus the SSA TRAJECTORY: starting from the first scan (t = 0), predicted surface vs. Δt compared with
the real curve -- the physically most meaningful test.

Outputs: outputs/stage5/{per_cube.csv, summary.csv, metrics_vs_dt.png, ssa_trajectories.png, examples_*.png}

    python stage5_research/02_evaluate.py --holdout -8        (~1.5 h with the full 1000-step sampler)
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
from snowlib.dataset import Experiment
from snowlib.diffusion import Diffusion, to_signed
from snowlib.metrics import surface_per_ice_voxel
from snowlib.conditional import CondDiffusion, CondUNet
from snowlib.physics import ArrheniusRate, coarsen, sigma_for
from snowlib.torch_data import CondPairs
from snowlib.splits import is_heldout, label, tag

p = argparse.ArgumentParser()
p.add_argument("--holdout", default="-8", help="held-out split (snowlib/splits.py)")
p.add_argument("--physics", default=None, help="physics calibration json (default outputs/stage5/physics_calibration.json)")
p.add_argument("--per_k_heldout", type=int, default=16, help="random cubes per (experiment, Δt), besides the t=0 cubes")
p.add_argument("--per_k_indist", type=int, default=6)
p.add_argument("--n_ens", type=int, default=4, help="diffusion samples per held-out cube")
p.add_argument("--ddim_steps", type=int, default=0,
               help="0 = full 1000-step DDPM (default; DDIM with few steps under-generates ice, see README)")
p.add_argument("--batch", type=int, default=32)
p.add_argument("--diffusion_run", default=None, help="default: outputs/stage4/improve/best.json if present, else the v1 run")
p.add_argument("--unet_run", default=None)
p.add_argument("--guidance", type=float, default=None, help="classifier-free guidance (needs a model trained with it)")
p.add_argument("--quick", action="store_true", help="smoke test: 2 cubes per set, 5-step sampler, no file outputs")
p.add_argument("--best", default=None, help="selection file; default: improve2/best.json, else improve/best.json")
p.add_argument("--out", default=None, help="default: outputs/stage5")
args = p.parse_args()
out = Path(args.out) if args.out else ROOT / "outputs/stage5"
if args.quick:                       # smoke test: never overwrite real results (it used to write into outputs/stage5)
    import tempfile
    out = Path(tempfile.mkdtemp(prefix="stage5_quick_"))
out.mkdir(parents=True, exist_ok=True)
best_file = Path(args.best) if args.best else next(
    (f for f in (ROOT / "outputs/stage4/improve2/best.json", ROOT / "outputs/stage4/improve/best.json") if f.exists()),
    ROOT / "outputs/stage4/improve/best.json")
best = json.load(open(best_file)) if best_file.exists() else {}
d_run = Path(args.diffusion_run or best.get("diffusion_run") or ROOT / f"outputs/stage4/diffusion_holdout{tag(args.holdout)}")
u_run = Path(args.unet_run or best.get("unet_run") or ROOT / f"outputs/stage4/unet_holdout{tag(args.holdout)}")
guidance = args.guidance if args.guidance is not None else best.get("guidance", 1.0)
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- models
law = ArrheniusRate()
_cal = json.load(open(args.physics or ROOT / "outputs/stage5/physics_calibration.json"))
law.coef = np.array(_cal["coef"])
law.has_s0, law.has_fresh = True, "fresh" in _cal.get("terms", [])
unet = CondUNet(u_run / "best.pt")
sampler = CondDiffusion(d_run / "best.pt", guidance=guidance)
print(f"U-Net: {u_run.name} (step {unet.step});  diffusion: {d_run.name} (step {sampler.step}), guidance {guidance}")
json.dump({"diffusion_run": str(d_run), "unet_run": str(u_run), "guidance": guidance, "n_ens": args.n_ens,
           "per_k_heldout": args.per_k_heldout, "selection_file": str(best_file)},
          open(out / "models_used.json", "w"), indent=1)
ctx_dir = ROOT / "outputs/stage4/pairs_ctx" if sampler.context else None
BINS = np.linspace(0, 1, 11)                        # calibration bins for probability forecasts
calib = {m: np.zeros((2, 10)) for m in ("unet", "diffusion_ens")}   # [count, observed ice] per bin
brier = {m: [] for m in calib}

# ---------------------------------------------------------------- test cubes
shards = sorted((ROOT / "outputs/stage4/pairs").glob("*.npz"))
held = [s for s in shards if is_heldout(s.stem, args.holdout)]
train = [s for s in shards if s not in held]
print("held-out experiments:", [s.stem for s in held])


def pick(ds, per_k, with_t0):
    idx = []
    for name in np.unique(ds.names):
        for k in np.unique(ds.meta[:, 1]):
            m = (ds.names == name) & (ds.meta[:, 1] == k)
            t0 = np.where(m & (ds.meta[:, 0] == 0))[0] if with_t0 else np.array([], int)
            rest = np.where(m & (ds.meta[:, 0] != 0))[0]
            idx += list(t0) + list(rng.choice(rest, min(per_k, len(rest)), replace=False))
    return idx


sets = {"held-out": (CondPairs(held, "all", ctx_dir=ctx_dir), True, args.per_k_heldout, args.n_ens),
        "in-dist": (CondPairs(train, "val", ctx_dir=ctx_dir), False, args.per_k_indist, 1)}

rows, examples = [], {}
for set_name, (ds, with_t0, per_k, n_ens) in sets.items():
    idx = pick(ds, per_k, with_t0)
    if args.quick:
        idx, args.ddim_steps = idx[:2], 5
    print(f"\n[{set_name}] {len(idx)} cubes, {n_ens} diffusion sample(s) each", flush=True)
    # cubes x ensemble members (x2 with guidance) per GPU pass stays <= args.batch
    # (128 x 64^3 x 64 channels exceeds a PyTorch upsampling limit)
    bs = max(1, args.batch // (n_ens * (2 if sampler.cfg else 1)))
    for b in range(0, len(idx), bs):
        bi = idx[b:b + bs]
        x, y, c, *ctx = (torch.stack(v) for v in zip(*[ds[i] for i in bi]))
        prob = unet.prob(x, c).cpu().numpy()
        samp = sampler.sample(x, c, n=n_ens, steps=args.ddim_steps, ctx=ctx[0] if ctx else None) \
            .view(n_ens, len(bi), *x.shape[2:]).cpu().numpy()
        for j, i in enumerate(bi):
            t, k = int(ds.meta[i, 0]), int(ds.meta[i, 1])
            name, exp = ds.names[i], Experiment.from_name(ds.names[i])
            xi, yi = x[j, 0].numpy() > 0, y[j, 0].numpy() > 0
            preds = {"copy": xi,
                     "physics": coarsen(xi, sigma_for(law(exp.mean_temp_C, exp.gradient_K_per_m,
                                                          surface_per_ice_voxel(xi), exp.snow_type == "DF"), 4 * k)),
                     "unet": prob[j] > 0.5,
                     "diffusion": samp[0, j]}
            if n_ens > 1:
                # ENSEMBLE forecast: the share of samples that say 'ice' is a probability; majority vote = point forecast
                p_ens = samp[:, j].mean(0)
                preds["diffusion_ens"] = p_ens > 0.5
                if set_name == "held-out":
                    for mth, pp in (("unet", prob[j]), ("diffusion_ens", p_ens)):
                        b_ = np.clip(np.digitize(pp.ravel(), BINS) - 1, 0, 9)
                        calib[mth][0] += np.bincount(b_, minlength=10)
                        calib[mth][1] += np.bincount(b_, weights=yi.ravel().astype(float), minlength=10)
                        brier[mth].append(float(np.mean((pp - yi) ** 2)))
            changed, s_true = xi != yi, surface_per_ice_voxel(yi)
            for mth, pr in preds.items():
                rows.append({"set": set_name, "experiment": name, "t": t, "dt_h": 4 * k, "method": mth,
                             "true_surface": s_true, "pred_surface": surface_per_ice_voxel(pr),
                             "ice_iou": (pr & yi).sum() / max((pr | yi).sum(), 1),
                             "change_recall": (pr[changed] == yi[changed]).mean() if changed.any() else np.nan,
                             "ice_frac_err": abs(pr.mean() - yi.mean())})
            if set_name == "held-out" and t == 0 and (name, k) not in examples:
                examples[(name, k)] = (xi, yi, samp[:, j], prob[j], preds["physics"])
        print(f"  {min(b + bs, len(idx))}/{len(idx)}", flush=True)

df = pd.DataFrame(rows)
df["ssa_ratio"] = df.pred_surface / df.true_surface
df.to_csv(out / "per_cube.csv", index=False)
M = ["copy", "physics", "unet", "diffusion"] + (["diffusion_ens"] if "diffusion_ens" in set(df.method) else [])
cols = ["ice_iou", "change_recall", "ice_frac_err", "ssa_ratio"]
summ = df.groupby(["set", "method"])[cols].mean().reindex(pd.MultiIndex.from_product([["in-dist", "held-out"], M]))
summ["ssa_abs_err"] = df.assign(e=(df.ssa_ratio - 1).abs()).groupby(["set", "method"]).e.mean()
summ.to_csv(out / "summary.csv")
print("\n", summ.round(3).to_string())

# ---------------------------------------------------------------- calibration of probability forecasts (held-out)
if brier["diffusion_ens"]:
    cal = {m: {"brier": float(np.mean(brier[m])), "bin_count": calib[m][0].tolist(),
               "observed_ice": (calib[m][1] / np.maximum(calib[m][0], 1)).tolist()} for m in calib}
    json.dump(cal, open(out / "calibration.json", "w"), indent=1)
    print(f"\nBrier score (lower = better): U-Net {cal['unet']['brier']:.4f}   diffusion ensemble "
          f"({args.n_ens} samples) {cal['diffusion_ens']['brier']:.4f}")
    fig, ax = plt.subplots(figsize=(5, 5))
    centres = (BINS[:-1] + BINS[1:]) / 2
    for m in calib:
        ok = calib[m][0] > 0
        ax.plot(centres[ok], (calib[m][1] / np.maximum(calib[m][0], 1))[ok], "o-", label=f"{m} (Brier {cal[m]['brier']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfectly calibrated")
    ax.set_xlabel("forecast probability of ice"); ax.set_ylabel("observed frequency of ice"); ax.legend(fontsize=8)
    ax.set_title(f"calibration on held-out cubes ({label(args.holdout)})", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "calibration.png", dpi=110); plt.close(fig)

# ---------------------------------------------------------------- metrics vs Δt (held-out)
h = df[df.set == "held-out"]
fig, ax = plt.subplots(1, 4, figsize=(18, 4))
for j, (col, lab) in enumerate([("ice_iou", "ice IoU ↑"), ("change_recall", "change recall ↑"),
                                ("ice_frac_err", "ice-fraction error ↓"), ("ssa_ratio", "SSA ratio (1 = right)")]):
    for mth in M:
        g = h[h.method == mth].groupby("dt_h")[col].mean()
        ax[j].plot(g.index, g.values, "o-", label=mth)
    if col == "ssa_ratio":
        ax[j].axhline(1, color="k", lw=0.8)
    ax[j].set_xlabel("prediction horizon Δt (h)"); ax[j].set_title(lab, fontsize=10); ax[j].set_xscale("log")
    ax[j].set_xticks([4, 12, 24, 48, 96], ["4", "12", "24", "48", "96"])
ax[0].legend()
fig.suptitle(f"held-out experiments, {label(args.holdout)} (never seen in training)", fontsize=11)
fig.tight_layout(); fig.savefig(out / "metrics_vs_dt.png", dpi=110); plt.close(fig)

# ---------------------------------------------------------------- SSA trajectory from t = 0
t0 = h[h.t == 0]
names = sorted(t0.experiment.unique())
fig, ax = plt.subplots(1, len(names), figsize=(4.5 * len(names), 4), squeeze=False)
for j, nm in enumerate(names):
    d = t0[t0.experiment == nm]
    truth = d[d.method == "copy"].groupby("dt_h").true_surface.mean()
    start = d[d.method == "copy"].pred_surface.mean()            # copy's surface = the t = 0 surface
    ax[0, j].plot([0] + list(truth.index), [start] + list(truth.values), "k-o", lw=2, label="real scans")
    for mth in M[1:]:
        g = d[d.method == mth].groupby("dt_h").pred_surface.mean()
        ax[0, j].plot([0] + list(g.index), [start] + list(g.values), "o--", label=mth)
    ax[0, j].set_title(nm, fontsize=10); ax[0, j].set_xlabel("hours after first scan")
ax[0, 0].set_ylabel("surface per ice voxel (∝ SSA)"); ax[0, 0].legend(fontsize=8)
fig.suptitle(f"predicting the SSA decay of unseen snow ({label(args.holdout)}) from its first scan", fontsize=11)
fig.tight_layout(); fig.savefig(out / "ssa_trajectories.png", dpi=110); plt.close(fig)

# ---------------------------------------------------------------- example slices
for nm in names:
    ks = sorted(k for (n, k) in examples if n == nm)
    fig, ax = plt.subplots(len(ks), 7, figsize=(15, 2.3 * len(ks)), squeeze=False)
    heads = ["now (0 h)", "real future", "diffusion #1", "diffusion #2", "diffusion #3",
             "U-Net probability", "physics"]
    for r, k in enumerate(ks):
        xi, yi, samp, pr, ph = examples[(nm, k)]
        c = xi.shape[0] // 2
        imgs = [xi[c], yi[c], samp[0][c], samp[min(1, len(samp) - 1)][c], samp[min(2, len(samp) - 1)][c], pr[c], ph[c]]
        for q, im in enumerate(imgs):
            ax[r, q].imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); ax[r, q].axis("off")
            if r == 0:
                ax[r, q].set_title(heads[q], fontsize=9)
        ax[r, 0].text(-8, 32, f"+{4 * k} h", rotation=90, va="center", fontsize=10)
    fig.suptitle(f"{nm} (held out): middle slice, predictions made from the first scan", fontsize=11)
    fig.tight_layout(); fig.savefig(out / f"examples_{nm}.png", dpi=100); plt.close(fig)
print(f"\nsaved to {out}")
