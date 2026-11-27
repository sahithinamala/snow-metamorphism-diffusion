"""Step 3: put NUMBERS on the transformation, for every 4-hour scan.

Whole volume (1.5 GB per scan): ice fraction, vertical ice profile, voxels gained/lost since last scan.
Centre 400^3 cube (3.4 mm): SSA, optical grain diameter, number of ice pieces (marching cubes is slow on the full volume).

Writes outputs/stage1/<experiment>/metrics.csv + metrics_over_time.png + vertical_profiles.png

    python stage1_explore/03_metrics.py DF_light_grad_10_3      (~10 min)
"""
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib import metrics as M
from snowlib.dataset import Experiment, VOXEL_UM, available_experiments, center_crop, open_experiment, scan_hours

CROP = 400
name = sys.argv[1] if len(sys.argv) > 1 else available_experiments()[0]
out = ROOT / "outputs" / "stage1" / name
out.mkdir(parents=True, exist_ok=True)
a = open_experiment(name)
T = a.shape[0]
crop = center_crop(CROP, a.shape[1:])

rows, profiles, prev = [], [], None
for t in range(T):
    t0 = time.time()
    vol = a[t].astype(bool)                       # full 3D scan
    row = {"t": t, "hours": scan_hours(t), "ice_fraction_full": M.ice_fraction(vol)}
    row.update({f"crop_{k}": v for k, v in M.summary(vol[crop]).items()})
    if prev is not None:
        row.update({f"step_{k}": v for k, v in M.change(prev, vol).items()})
    profiles.append(M.vertical_profile(vol))
    rows.append(row)
    prev = vol
    print(f"{scan_hours(t):3d} h  ice {row['ice_fraction_full']:.4f}  SSA {row['crop_ssa_m2_kg']:6.1f} m²/kg  "
          f"d_opt {row['crop_optical_diameter_um']:5.0f} µm  pieces {row['crop_n_ice_pieces']:6.0f}  ({time.time() - t0:.0f}s)")

df = pd.DataFrame(rows)
df.to_csv(out / "metrics.csv", index=False)
np.save(out / "vertical_profiles.npy", np.stack(profiles))

# --- plots -------------------------------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(14, 7))
panels = [
    ("ice_fraction_full", "ice fraction (whole sample)", None),
    ("crop_density_kg_m3", "snow density, kg/m³ (centre cube)", None),
    ("crop_ssa_m2_kg", "specific surface area, m²/kg", "↓ = grains getting rounder/bigger"),
    ("crop_optical_diameter_um", "optical grain diameter, µm", "↑ = coarsening"),
    ("crop_n_ice_pieces", "separate ice pieces (centre cube)", None),
]
for x, (col, lab, note) in zip(ax.flat, panels):
    x.plot(df.hours, df[col], "o-", ms=3)
    x.set_title(lab + (f"\n{note}" if note else ""), fontsize=9); x.set_xlabel("hours")
x = ax.flat[5]
x.plot(df.hours, 100 * df.step_gained, "g.-", label="ice appeared")
x.plot(df.hours, 100 * df.step_lost, "r.-", label="ice vanished")
x.set_title("% of all voxels changing in each 4 h step", fontsize=9); x.set_xlabel("hours"); x.legend(fontsize=8)
fig.suptitle(Experiment.from_name(name).describe(), fontsize=10)
fig.tight_layout()
fig.savefig(out / "metrics_over_time.png", dpi=110)
plt.close(fig)

P = np.stack(profiles)                          # (T, Z)
z_mm = np.arange(P.shape[1]) * VOXEL_UM / 1000
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for t in np.linspace(0, T - 1, 6).astype(int):
    ax[0].plot(z_mm, P[t], label=f"{scan_hours(t)} h")
ax[0].set_xlabel("z (mm)"); ax[0].set_ylabel("ice fraction of layer"); ax[0].legend(fontsize=8)
ax[0].set_title("ice fraction per horizontal layer", fontsize=9)
im = ax[1].imshow((P - P[0]).T, aspect="auto", cmap="RdBu", origin="lower",
                  extent=[0, scan_hours(T - 1), 0, z_mm[-1]], vmin=-0.05, vmax=0.05)
ax[1].set_xlabel("hours"); ax[1].set_ylabel("z (mm)")
ax[1].set_title("change vs. 0 h (blue = more ice, red = less): does ice migrate along z?", fontsize=9)
fig.colorbar(im, ax=ax[1])
fig.tight_layout()
fig.savefig(out / "vertical_profiles.png", dpi=110)
print(f"saved to {out}")
