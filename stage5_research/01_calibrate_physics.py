"""Stage 5, step 1: calibrate the physics baseline (snowlib/physics.py) on the TRAINING experiments only.

For each training experiment and horizon Δt: find the blur sigma whose prediction has the same surface per ice
voxel (∝ SSA) as the real future, on 24 cubes. Then fit sigma² = 2·D·Δt per experiment, and the Arrhenius law
ln D = a - b/T + c·grad across experiments. The held-out experiments never enter this.

Writes outputs/stage5/physics_calibration.json + physics_calibration.png

    python stage5_research/01_calibrate_physics.py --holdout -8
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.dataset import Experiment
from snowlib.metrics import surface_per_ice_voxel
from snowlib.physics import ArrheniusRate, coarsen
from snowlib.torch_data import CondPairs

p = argparse.ArgumentParser()
p.add_argument("--holdout", type=int, default=-8)
p.add_argument("--per_k", type=int, default=24)
args = p.parse_args()
out = ROOT / "outputs/stage5"
out.mkdir(parents=True, exist_ok=True)
SIGMAS = np.array([0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0])

rows = []
for shard in sorted((ROOT / "outputs/stage4/pairs").glob("*.npz")):
    exp = Experiment.from_name(shard.stem)
    if exp.mean_temp_C == args.holdout:
        continue
    ds = CondPairs([shard], "train")
    rng = np.random.default_rng(0)
    sig_k, s0s = {}, []
    for k in np.unique(ds.meta[:, 1]):
        idx = rng.choice(np.where(ds.meta[:, 1] == k)[0], args.per_k, replace=False)
        cubes = [(ds[i][0][0].numpy() > 0, ds[i][1][0].numpy() > 0) for i in idx]
        true_s = np.nanmean([surface_per_ice_voxel(y) for _, y in cubes])
        s0s.append(np.nanmean([surface_per_ice_voxel(x) for x, _ in cubes]))
        pred_s = [np.nanmean([surface_per_ice_voxel(coarsen(x, s)) for x, _ in cubes]) for s in SIGMAS]
        # surface decreases with sigma: interpolate the sigma where predicted surface == true surface
        order = np.argsort(pred_s)
        sig_k[int(k)] = float(np.interp(true_s, np.array(pred_s)[order], SIGMAS[order]))
    dts = np.array([4 * k for k in sig_k]); s2 = np.array([sig_k[k] ** 2 for k in sig_k])
    D = max(float((s2 @ dts) / (2 * dts @ dts)), 1e-4)        # least squares through the origin: s² = 2 D Δt
    rows.append({"name": exp.name, "temp": exp.mean_temp_C, "grad": exp.gradient_K_per_m, "D": D,
                 "s0": float(np.mean(s0s)),
                 "sigma_by_dt": {int(4 * k): v for k, v in sig_k.items()}})
    print(f"{exp.name:22s}  D = {D:.4f} vox²/h   sigma(Δt): " +
          " ".join(f"{4 * k}h:{v:.2f}" for k, v in sig_k.items()), flush=True)

T_, G_, D_, S_ = ([r[k] for r in rows] for k in ("temp", "grad", "D", "s0"))
law3 = ArrheniusRate().fit(T_, G_, D_)
law = ArrheniusRate().fit(T_, G_, D_, s0=S_)            # the one used in Stage 5
rms = lambda L, use_s0: np.sqrt(np.mean([np.log(L(t, g, s if use_s0 else None) / d) ** 2 for t, g, d, s in zip(T_, G_, D_, S_)]))
print(f"\nArrhenius fit (T, grad):     ln D = {law3.coef[0]:.2f} - {law3.coef[1]:.0f}/T + {law3.coef[2]:.4f}·grad"
      f"   rms error in ln D {rms(law3, False):.2f}")
print(f"Arrhenius fit (T, grad, s0): ln D = {law.coef[0]:.2f} - {law.coef[1]:.0f}/T + {law.coef[2]:.4f}·grad"
      f" + {law.coef[3]:.2f}·ln(s0)   rms error in ln D {rms(law, True):.2f}   <- used in Stage 5")
for g in (0, 10, 40, 100):
    print(f"  predicted D at {args.holdout} °C, {g:3d} K/m (s0 = 0.35): {law(args.holdout, g, 0.35):.4f}")
json.dump({"holdout": args.holdout, "coef": law.coef.tolist(), "coef_without_s0": law3.coef.tolist(), "experiments": rows},
          open(out / "physics_calibration.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
for r in rows:
    d = r["sigma_by_dt"]
    ax[0].plot(list(d), [v ** 2 for v in d.values()], "o-", ms=3, label=f"{r['name']}")
ax[0].set_xlabel("Δt (hours)"); ax[0].set_ylabel("σ² that matches real surface"); ax[0].legend(fontsize=6)
ax[0].set_title("is coarsening ~ diffusive (σ² ∝ Δt)?", fontsize=10)
for r in rows:
    ax[1].scatter(1000 / (r["temp"] + 273.15), np.log(r["D"]), s=15 + r["grad"] / 2)
tt = np.linspace(-18, -2, 50)
for g in (0, 100):
    ax[1].plot(1000 / (tt + 273.15), [np.log(law3(t, g)) for t in tt], "--", label=f"fit (T, grad), grad {g} K/m")
ax[1].axvline(1000 / (args.holdout + 273.15), color="r", lw=0.8, label=f"held out ({args.holdout} °C)")
ax[1].set_xlabel("1000 / T (K⁻¹)  ← warmer"); ax[1].set_ylabel("ln D"); ax[1].legend(fontsize=8)
ax[1].set_title("Arrhenius law for the coarsening rate (dot size ∝ gradient)", fontsize=10)
fig.tight_layout(); fig.savefig(out / "physics_calibration.png", dpi=110)
print(f"saved to {out}")
