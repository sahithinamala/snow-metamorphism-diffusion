"""Stage 1, step 5: compare ALL experiments side by side (needs 03_metrics.py + 02_visualize.py per experiment).

Writes to outputs/stage1/_comparison/:
  metrics_all.png        SSA, optical diameter, density, ice pieces vs time for every experiment, coloured by
                         condition, one panel row per question:
                           - effect of the temperature GRADIENT (DF light -3 °C; RG light -3 °C)
                           - effect of TEMPERATURE              (RG light, 10 / 40 / 100 K/m at -3 / -8 / -17 °C)
                           - effect of SNOW TYPE / DENSITY       (all iso -3 °C runs + RG dense)
  ssa_decay_summary.png  relative SSA loss after 164 h (or the last scan) per experiment, as bars
  start_end_gallery.png  the centre zoom window at the first and last scan, for every experiment
  summary.csv            one row per experiment: start/end SSA, d_opt, density, settling

    python stage1_explore/05_compare.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.dataset import Experiment, open_experiment

S1 = ROOT / "outputs/stage1"
out = S1 / "_comparison"; out.mkdir(parents=True, exist_ok=True)
runs = {p.parent.name: pd.read_csv(p) for p in sorted(S1.glob("*/metrics.csv")) if not p.parent.name.startswith("_")}
print(f"{len(runs)} experiments with metrics: {list(runs)}")
E = {n: Experiment.from_name(n) for n in runs}

# ---------------------------------------------------------------- summary table
rows = []
for n, d in runs.items():
    e, ok = E[n], d.dropna(subset=["crop_ssa_m2_kg"])
    al = ROOT / f"outputs/stage4/alignment/{n}.npz"
    settle = float(np.load(al)["shifts"][:, -1].sum()) if al.exists() else np.nan
    rows.append({"experiment": n, "snow": e.snow_type, "density": e.density, "gradient": e.gradient_K_per_m,
                 "temp": e.mean_temp_C, "scans": len(d), "last_h": int(d.hours.max()),
                 "ssa_start": ok.crop_ssa_m2_kg.iloc[0], "ssa_end": ok.crop_ssa_m2_kg.iloc[-1],
                 "ssa_loss_pct": 100 * (1 - ok.crop_ssa_m2_kg.iloc[-1] / ok.crop_ssa_m2_kg.iloc[0]),
                 "dopt_start_um": ok.crop_optical_diameter_um.iloc[0], "dopt_end_um": ok.crop_optical_diameter_um.iloc[-1],
                 "density_start": ok.crop_density_kg_m3.iloc[0], "density_end": ok.crop_density_kg_m3.iloc[-1],
                 "max_step_change_pct": 100 * float((d.step_gained + d.step_lost).max()),
                 "settling_top_voxels": settle})
summ = pd.DataFrame(rows).sort_values(["snow", "density", "temp", "gradient"], ascending=[True, True, False, True])
summ.to_csv(out / "summary.csv", index=False)
print(summ.round(1).to_string(index=False))

# ---------------------------------------------------------------- metrics vs time, grouped by question
groups = {
    "gradient (DF light, −3 °C)": [n for n in runs if E[n].snow_type == "DF" and E[n].mean_temp_C == -3],
    "gradient (RG light, −3 °C)": [n for n in runs if E[n].snow_type == "RG" and E[n].density == "light" and E[n].mean_temp_C == -3],
    "temperature (RG light, graded)": [n for n in runs if E[n].snow_type == "RG" and E[n].density == "light" and E[n].gradient_K_per_m > 0],
    "snow type / density": [n for n in runs if (E[n].gradient_K_per_m == 0 and E[n].mean_temp_C == -3)
                            or E[n].density == "dense"],
}
cols = [("crop_ssa_m2_kg", "SSA (m²/kg)"), ("crop_optical_diameter_um", "optical diameter (µm)"),
        ("crop_density_kg_m3", "density (kg/m³)"), ("crop_n_ice_pieces", "ice pieces (400³ cube)")]
fig, ax = plt.subplots(len(groups), len(cols), figsize=(20, 4.2 * len(groups)), squeeze=False)
for r, (gname, members) in enumerate(groups.items()):
    for n in sorted(members, key=lambda n: (E[n].mean_temp_C, E[n].gradient_K_per_m)):
        e, d = E[n], runs[n]
        if "temperature" in gname:
            color = {-3: "tab:red", -8: "tab:purple", -17: "tab:blue"}[e.mean_temp_C]
            ls = {10: ":", 40: "--", 100: "-"}[e.gradient_K_per_m]
        elif "gradient" in gname:
            color = plt.cm.viridis(e.gradient_K_per_m / 110); ls = "-"
        else:
            color = {"DF": "tab:green", "RG": "tab:orange", "FC": "tab:brown", "DH": "tab:gray"}[e.snow_type]
            ls = "-" if e.density == "light" and e.gradient_K_per_m == 0 else "--"
        for c, (col, lab) in enumerate(cols):
            ax[r, c].plot(d.hours, d[col], ls, color=color, lw=1.6, label=n)
            ax[r, c].set_title(f"{lab}\n{gname}", fontsize=9)
    ax[r, -1].legend(fontsize=6.5, loc="best")
for a in ax[-1]:
    a.set_xlabel("hours")
fig.tight_layout(); fig.savefig(out / "metrics_all.png", dpi=100); plt.close(fig)

# ---------------------------------------------------------------- SSA loss bars
fig, ax = plt.subplots(figsize=(12, 4.5))
c = [{"DF": "tab:green", "RG": "tab:orange", "FC": "tab:brown", "DH": "tab:gray"}[s] for s in summ.snow]
ax.bar(range(len(summ)), summ.ssa_loss_pct, color=c)
ax.set_xticks(range(len(summ)), summ.experiment, rotation=60, ha="right", fontsize=8)
ax.set_ylabel(f"SSA loss over the experiment (%)"); ax.set_title("how much each sample transformed (colour = snow type)")
fig.tight_layout(); fig.savefig(out / "ssa_decay_summary.png", dpi=110); plt.close(fig)

# ---------------------------------------------------------------- start/end gallery (centre 300² window, mid-height)
names = list(summ.experiment)
fig, ax = plt.subplots(2, len(names), figsize=(1.9 * len(names), 4.4), squeeze=False)
for j, n in enumerate(names):
    a = open_experiment(n)
    T, Z, Y, X = a.shape
    win = (Z // 2, slice(Y // 2 - 150, Y // 2 + 150), slice(X // 2 - 150, X // 2 + 150))
    last = int(runs[n].dropna(subset=["crop_ssa_m2_kg"]).t.iloc[-1])
    for r, t in enumerate((0, last)):
        ax[r, j].imshow(a[(t,) + win], cmap="gray", interpolation="nearest"); ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
    ax[0, j].set_title(n.replace("_", "\n", 2), fontsize=7)
ax[0, 0].set_ylabel("0 h"); ax[1, 0].set_ylabel("last scan")
fig.suptitle("every experiment: centre 2.55 mm window at mid-height, first vs last scan (white = ice)", fontsize=11)
fig.tight_layout(); fig.savefig(out / "start_end_gallery.png", dpi=110)
print(f"saved to {out}")
