"""Stage 2, step 1: measure the settling and check that tracking it really lines up the snow.

Saves outputs/stage2/<experiment>/z_shifts.npz and alignment_check.png

Check: take random cubes at time t and the cube k scans later
  (a) at the SAME coordinates          -> overlap is poor, because the snow sank
  (b) at the TRACKED (settled) position -> overlap should be clearly higher
Overlap = IoU (intersection over union) of the ice: |ice_a AND ice_b| / |ice_a OR ice_b|, 1 = identical.

    python stage2_baseline/01_alignment.py DF_light_grad_10_3     (~3 min)
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.alignment import measure_z_shifts, track_z
from snowlib.dataset import available_experiments, open_experiment, scan_hours

name = sys.argv[1] if len(sys.argv) > 1 else available_experiments()[0]
out = ROOT / "outputs" / "stage2" / name
out.mkdir(parents=True, exist_ok=True)
a = open_experiment(name)
T, Z, Y, X = a.shape

zc, shifts = measure_z_shifts(a)
np.savez(out / "z_shifts.npz", z_centres=zc, shifts=shifts)
print("z-slab centres:", zc.round(0))
print("mean downward shift per 4 h at each height:", shifts.mean(0).round(2))
print("total sinking over the experiment (voxels):", shifts.sum(0).round(0))


def iou(p, q):
    return (p & q).sum() / max((p | q).sum(), 1)


rng = np.random.default_rng(0)
N, ks = 64, [1, 3, 6, 12]
res = {k: {"same": [], "tracked": []} for k in ks}
for _ in range(25):
    t = int(rng.integers(0, T - max(ks)))
    z0, y0, x0 = int(rng.integers(150, Z - N - 50)), int(rng.integers(0, Y - N)), int(rng.integers(0, X - N))
    src = a[t, z0:z0 + N, y0:y0 + N, x0:x0 + N].astype(bool)
    for k in ks:
        same = a[t + k, z0:z0 + N, y0:y0 + N, x0:x0 + N].astype(bool)
        zt = int(round(track_z(z0, t, k, zc, shifts)))
        tracked = a[t + k, zt:zt + N, y0:y0 + N, x0:x0 + N].astype(bool)
        res[k]["same"].append(iou(src, same))
        res[k]["tracked"].append(iou(src, tracked))

print("\nIoU between a cube and the 'same' cube k scans later (1 = identical)")
for k in ks:
    print(f"  k={k:2d} ({scan_hours(k):3d} h): same coords {np.mean(res[k]['same']):.3f}   "
          f"tracked {np.mean(res[k]['tracked']):.3f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
hours = [scan_hours(t) for t in range(T - 1)]
for i in range(len(zc)):
    ax[0].plot(hours, shifts[:, i], label=f"z≈{zc[i]:.0f}")
ax[0].set_xlabel("hours"); ax[0].set_ylabel("downward shift per 4 h (voxels)")
ax[0].set_title("settling speed at different heights"); ax[0].legend(fontsize=7)
w = 0.35
xs = np.arange(len(ks))
ax[1].bar(xs - w / 2, [np.mean(res[k]["same"]) for k in ks], w, label="same coordinates")
ax[1].bar(xs + w / 2, [np.mean(res[k]["tracked"]) for k in ks], w, label="tracked (settling removed)")
ax[1].set_xticks(xs, [f"{scan_hours(k)} h" for k in ks]); ax[1].set_ylabel("ice IoU with the start cube")
ax[1].set_title("does tracking line the snow up?"); ax[1].legend()
fig.tight_layout()
fig.savefig(out / "alignment_check.png", dpi=110)
print(f"saved to {out}")
