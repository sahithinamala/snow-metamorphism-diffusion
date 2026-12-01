"""Stage 5, step 4: what makes snow SETTLE? (README §14: "check across all 20 experiments whether gradient,
temperature and snow type explain how much each sample settles").

Input: the per-scan settling measured for every experiment when the Stage 4 pairs were made
(outputs/stage4/alignment/<exp>.npz: shifts[t, i] = how far the snow at height z_centres[i] moved down between
scan t and t+1, from phase cross-correlation of 7 horizontal slabs).

Per experiment:
  strain(t)   = (sink of the top slab - sink of the bottom slab) / their distance: the fraction by which the
                column has compacted after t hours (0.01 = 1% shorter)
  final strain, strain after 24 h, and the late rate (last 48 h, % per day): does compaction slow down?
Then: which conditions explain the final strain? Rank correlations with each candidate driver, and small linear
models compared by LEAVE-ONE-OUT error (20 experiments are few, so a model must predict experiments it was not
fitted on to count as an explanation).

Outputs: outputs/stage5/settling/{settling.csv, models.csv, settling.png}      (CPU, < 1 min)
"""
import itertools
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.dataset import HOURS_PER_SCAN, Experiment

out = ROOT / "outputs/stage5/settling"
out.mkdir(parents=True, exist_ok=True)
s1 = pd.read_csv(ROOT / "outputs/stage1/_comparison/summary.csv").set_index("experiment")

rows, curves = [], {}
for f in sorted((ROOT / "outputs/stage4/alignment").glob("*.npz")):
    d = np.load(f)
    zc, sh = d["z_centres"], d["shifts"]                    # (n_slabs,), (T-1, n_slabs)
    sink = np.vstack([np.zeros(sh.shape[1]), np.cumsum(sh, 0)])   # cumulative sink of each slab, (T, n_slabs)
    strain = (sink[:, -1] - sink[:, 0]) / (zc[-1] - zc[0])
    hours = np.arange(len(strain)) * HOURS_PER_SCAN
    curves[f.stem] = (hours, strain)
    e = Experiment.from_name(f.stem)
    i24 = np.searchsorted(hours, 24)
    late = (strain[-1] - strain[-13]) / ((hours[-1] - hours[-13]) / 24) if len(strain) > 13 else np.nan
    r = s1.loc[f.stem]
    rows.append({"experiment": f.stem, "snow": e.snow_type, "density_class": e.density,
                 "gradient": e.gradient_K_per_m, "temp": e.mean_temp_C,
                 "density_start": r.density_start, "ssa_start": r.ssa_start, "hours": hours[-1],
                 "top_sink_vox": sink[-1, -1], "strain_24h_pct": 100 * strain[i24],
                 "strain_final_pct": 100 * strain[-1], "late_rate_pct_per_day": 100 * late,
                 "share_in_first_24h": strain[i24] / strain[-1] if strain[-1] > 1e-4 else np.nan})
df = pd.DataFrame(rows).sort_values("strain_final_pct", ascending=False)
df.to_csv(out / "settling.csv", index=False)
print(df.round(3).to_string(index=False))

# ---------------------------------------------------------------- which drivers explain the final strain?
df["is_DF"] = (df.snow == "DF").astype(float)
df["inv_T"] = 1000.0 / (df.temp + 273.15)
y = df.strain_final_pct.values
print("\nSpearman rank correlation of the final strain with each candidate driver:")
corr = {}
for c in ("is_DF", "density_start", "ssa_start", "temp", "gradient"):
    rho, pv = stats.spearmanr(df[c], y)
    corr[c] = (rho, pv)
    print(f"  {c:14s} rho {rho:+.2f}  p {pv:.3f}")

DRIVERS = ["is_DF", "density_start", "ssa_start", "inv_T", "gradient"]


def loo_rmse(cols):
    X = np.column_stack([np.ones(len(df))] + [df[c].values for c in cols])
    err = []
    for i in range(len(df)):
        m = np.arange(len(df)) != i
        beta, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        err.append(X[i] @ beta - y[i])
    return float(np.sqrt(np.mean(np.square(err))))


models = [{"drivers": "(none: predict the mean)", "n": 0, "loo_rmse_pct": loo_rmse([])}]
for n in (1, 2, 3):
    for cols in itertools.combinations(DRIVERS, n):
        models.append({"drivers": " + ".join(cols), "n": n, "loo_rmse_pct": loo_rmse(list(cols))})
mdf = pd.DataFrame(models).sort_values("loo_rmse_pct")
mdf.to_csv(out / "models.csv", index=False)
print("\nlinear models of the final strain, by leave-one-out error (% strain); best 10:")
print(mdf.head(10).round(3).to_string(index=False))
best = mdf.iloc[0]
X = np.column_stack([np.ones(len(df))] + [df[c].values for c in best.drivers.split(" + ")]) \
    if best.n else np.ones((len(df), 1))
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
print(f"\nbest: strain_final_% = {beta[0]:.3f}" + "".join(f" {b:+.4f}·{c}" for b, c in
      zip(beta[1:], best.drivers.split(" + ") if best.n else [])))

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
col = {"DF": "C3", "RG": "C0", "FC": "C2", "DH": "C1"}
for nm, (h, s) in curves.items():
    e = Experiment.from_name(nm)
    ax[0].plot(h, 100 * s, color=col[e.snow_type], lw=1.6 if e.snow_type == "DF" else 0.9,
               ls="--" if e.density == "dense" else "-", label=nm if e.snow_type != "RG" else None)
ax[0].set_xlabel("hours"); ax[0].set_ylabel("compaction strain (%)"); ax[0].legend(fontsize=6)
ax[0].set_title("settling over time (red DF, blue RG, green FC, orange DH; dashed = dense)", fontsize=9)
for t, c in df.groupby("snow"):
    ax[1].scatter(c.density_start, c.strain_final_pct, color=col[t], label=t, s=25 + c.gradient / 2)
ax[1].set_xlabel("initial density (kg/m³)"); ax[1].set_ylabel("final strain (%)"); ax[1].legend()
ax[1].set_title("final strain vs initial density (dot size ∝ gradient)", fontsize=9)
rho_vals = [corr[c][0] for c in corr]
ax[2].barh(list(corr), rho_vals, color=["C3" if abs(r) > 0.45 else "grey" for r in rho_vals])
ax[2].axvline(0, color="k", lw=0.8); ax[2].set_xlim(-1, 1)
ax[2].set_title("rank correlation with final strain", fontsize=9)
fig.tight_layout(); fig.savefig(out / "settling.png", dpi=110); plt.close(fig)
print(f"\nsaved to {out}")
