"""Stage 2, step 2: build the training samples.

A training sample = (input cube, target cube):
    input  = 64³ cube of the scan at time t
    target = the SAME snow k scans later (z position tracked through the settling, see 01_alignment.py)

Train / validation split is by POSITION, not by random sampling, so validation snow is never seen in training:
    train:      x in [0, 800)        validation: x in [864, 1300)      (64-voxel gap so cubes never overlap)

Cubes are stored bit-packed (8 voxels per byte) -> ~1 GB instead of 8 GB.

    python stage2_baseline/02_make_patches.py DF_light_grad_10_3 --k 6     (~6 min)
"""
import argparse
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.alignment import track_z
from snowlib.dataset import open_experiment, scan_hours

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--k", type=int, default=6, help="predict k scans ahead (k * 4 hours)")
p.add_argument("--n", type=int, default=64, help="cube edge length")
p.add_argument("--train_per_t", type=int, default=400)
p.add_argument("--val_per_t", type=int, default=80)
args = p.parse_args()

out = ROOT / "outputs" / "stage2" / args.name
sh = np.load(out / "z_shifts.npz")
zc, shifts = sh["z_centres"], sh["shifts"]
a = open_experiment(args.name)
T, Z, Y, X = a.shape
N, k = args.n, args.k
Z_TOP = Z - 1                      # last layer (z=899) is often empty -> never use it
SPLITS = {"train": (0, 800, args.train_per_t), "val": (864, X, args.val_per_t)}

cache: dict = {}   # scans t .. t+k stay in RAM (~1.5 GB each), so each scan is read from disk only once


def scan(t, oldest_needed):
    for old in [s for s in cache if s < oldest_needed]:
        del cache[old]
    if t not in cache:
        t0 = time.time()
        cache[t] = a[t].astype(bool)
        print(f"  loaded scan {t} ({scan_hours(t)} h) in {time.time() - t0:.1f}s", flush=True)
    return cache[t]


rng = np.random.default_rng(0)
data = {s: {"x": [], "y": [], "meta": []} for s in SPLITS}
for t in range(T - k):
    src, dst = scan(t, t), scan(t + k, t)
    for split, (xlo, xhi, n_per_t) in SPLITS.items():
        got = 0
        while got < n_per_t:
            z0 = int(rng.integers(0, Z_TOP - N))
            y0 = int(rng.integers(0, Y - N))
            x0 = int(rng.integers(xlo, xhi - N))
            zt = int(round(track_z(z0, t, k, zc, shifts)))
            if zt < 0 or zt + N > Z_TOP:
                continue
            data[split]["x"].append(np.packbits(src[z0:z0 + N, y0:y0 + N, x0:x0 + N]))
            data[split]["y"].append(np.packbits(dst[zt:zt + N, y0:y0 + N, x0:x0 + N]))
            data[split]["meta"].append((t, z0, y0, x0, zt))
            got += 1

fname = out / f"patches_k{k}_n{N}.npz"
np.savez(fname, n=N, k=k,
         **{f"{s}_{key}": np.stack(v[key]) for s, v in data.items() for key in ("x", "y", "meta")})
for s in SPLITS:
    print(f"{s}: {len(data[s]['x'])} pairs")
print(f"saved {fname}")
