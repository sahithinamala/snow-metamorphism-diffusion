"""Stage 4, step 1: training pairs from ALL experiments, with their conditions.

For each experiment (waits until its download has finished, so it can run alongside 00_download.py):
  1. load all scans into RAM (~64 GB, read with 8 threads)
  2. check for empty/missing scans (the Readme warns RG_light_iso_3 and RG_light_grad_40_8 have gaps)
  3. measure the settling (same method as Stage 2)  -> outputs/stage4/alignment/<exp>.npz
  4. for every start scan t and every horizon k in K, cut random 64³ cube pairs (now, same snow k scans later)
     and store the conditions [temperature, gradient, Δt]  -> outputs/stage4/pairs/<exp>.npz
Position split inside every experiment as in Stage 2: x < 800 train, x >= 864 val. Which EXPERIMENTS are held
out for Stage 5 is decided later, at training time.

    python stage4_conditional/01_make_pairs.py              (all experiments, ~10 min each)
    python stage4_conditional/01_make_pairs.py DF_light_iso_3
    python stage4_conditional/01_make_pairs.py --all_k --out_dir pairs_allk --holdout -8
        ALL 24 horizons (k = 1..24 scans = 4..96 h) instead of 5, for the training experiments of a split, into
        outputs/stage4/pairs_allk/. Reuses the saved settling alignment. Scoring / Stage 5 keep using pairs/,
        so their test cubes stay the same.
"""
import argparse
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.alignment import measure_z_shifts, track_z
from snowlib.dataset import DATA_DIR, Experiment, open_experiment, zarr_path

ALL = ["DF_light_grad_10_3", "DF_light_grad_40_3", "DF_light_grad_100_3", "DF_light_iso_3", "DF_light_iso_8",
       "DH_light_iso_3", "FC_light_iso_3", "RG_dense_grad_10_3", "RG_dense_grad_40_3", "RG_dense_grad_100_3",
       "RG_light_grad_10_3", "RG_light_grad_10_8", "RG_light_grad_10_17", "RG_light_grad_40_3",
       "RG_light_grad_40_8", "RG_light_grad_40_17", "RG_light_grad_100_3", "RG_light_grad_100_8",
       "RG_light_grad_100_17", "RG_light_iso_3"]
K = [1, 3, 6, 12, 24]                  # horizons in scans: 4, 12, 24, 48, 96 h  (--all_k: 1..24)
PAIRS_DIR = "pairs"
N = 64
PER_T_K = {"train": 16, "val": 4}      # cubes per (start scan, horizon)
X_SPLIT = {"train": (0, 800), "val": (864, None)}
OUT = ROOT / "outputs" / "stage4"
# RG_light_grad_40_8 has 39 scans; the authors say 148-164 h are missing. Steps 0..36 each change ~3 % of voxels but
# step 37->38 changes 11 % -> scan 38 comes after the gap (probably 164 h), so its t*4 h = 152 h label is wrong.
KNOWN_TIME_GAPS = {"RG_light_grad_40_8": [38]}


def downloaded(name):
    return zarr_path(name).exists() and not (DATA_DIR / f"{name}_seg.zarr.zip").exists()


def process(name):
    out_pairs = OUT / PAIRS_DIR / f"{name}.npz"
    if out_pairs.exists():
        print(f"[skip] {name}: pairs exist"); return
    while not downloaded(name):
        print(f"[wait] {name} not downloaded yet ({time.strftime('%X')})", flush=True); time.sleep(120)

    exp = Experiment.from_name(name)
    a = open_experiment(name)
    T, Z, Y, X = a.shape
    print(f"\n=== {exp.describe()}\n    shape {a.shape}, attrs {dict(a.attrs) or '{}'}", flush=True)
    t0 = time.time()
    vol = np.empty(a.shape, dtype=bool)

    def load(t):
        vol[t] = a[t].astype(bool)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(load, range(T)))
    print(f"    loaded {vol.nbytes / 1e9:.0f} GB in {time.time() - t0:.0f}s", flush=True)

    # --- missing / empty scans ---
    ice = np.array([vol[t, Z // 4: 3 * Z // 4, ::8, ::8].mean() for t in range(T)])
    # a broken scan can be partly filled (RG_light_iso_3 at 104 h: 40% of normal ice), so flag any scan whose
    # ice fraction is more than 30% away from the experiment median (real change over 7 days is far smaller)
    valid = np.abs(ice / np.median(ice) - 1) < 0.3
    # scans that LOOK fine but sit after an undocumented time gap: their t*4 h label would be wrong
    for t in KNOWN_TIME_GAPS.get(name, []):
        valid[t] = False
    if not valid.all():
        print(f"    WARNING empty/broken scans at t = {np.where(~valid)[0].tolist()} -> excluded", flush=True)

    # --- settling ---
    al = OUT / "alignment" / f"{name}.npz"
    if PAIRS_DIR != "pairs" and al.exists():         # extra pair sets reuse the alignment of the original build
        d = np.load(al); zc, shifts, valid = d["z_centres"], d["shifts"], d["valid"]
        print(f"    reusing {al.name}: top sinks {shifts[:, -1].sum():.0f} voxels", flush=True)
    else:
        zc, shifts = measure_z_shifts(vol)
        valid = _settling_fix(name, zc, shifts, valid, ice, T)
    xs_k = _cut_pairs(name, exp, vol, valid, zc, shifts, T, Z, Y, X)
    _save(out_pairs, xs_k, t0, name)
    del vol


def _settling_fix(name, zc, shifts, valid, ice, T):
    bad = ~(valid[:-1] & valid[1:])                     # steps touching an invalid scan: use neighbours' average
    for t in np.where(bad)[0]:
        good = [s for s in (t - 1, t + 1) if 0 <= s < T - 1 and not bad[s]]
        shifts[t] = np.mean([shifts[s] for s in good], 0) if good else 0
    (OUT / "alignment").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "alignment" / f"{name}.npz", z_centres=zc, shifts=shifts, ice=ice, valid=valid)
    print(f"    settling: top sinks {shifts[:, -1].sum():.0f} voxels, bottom {shifts[:, 0].sum():.0f}", flush=True)
    return valid


def _cut_pairs(name, exp, vol, valid, zc, shifts, T, Z, Y, X):
    # --- pairs ---
    rng = np.random.default_rng(zlib.crc32(name.encode()))   # reproducible per experiment
    xs, ys, conds, metas, splits = [], [], [], [], []
    for k in K:
        for t in range(T - k):
            if not (valid[t] and valid[t + k]):
                continue
            for split, n_cubes in PER_T_K.items():
                xlo, xhi = X_SPLIT[split]
                xhi = X if xhi is None else xhi
                got, tries = 0, 0
                while got < n_cubes and tries < 50 * n_cubes:
                    tries += 1
                    z0, y0 = int(rng.integers(0, Z - 1 - N)), int(rng.integers(0, Y - N))
                    x0 = int(rng.integers(xlo, xhi - N))
                    zt = int(round(track_z(z0, t, k, zc, shifts)))
                    if zt < 0 or zt + N > Z - 1:
                        continue
                    xs.append(np.packbits(vol[t, z0:z0 + N, y0:y0 + N, x0:x0 + N]))
                    ys.append(np.packbits(vol[t + k, zt:zt + N, y0:y0 + N, x0:x0 + N]))
                    conds.append(exp.cond_vector(dt_hours=4 * k))
                    metas.append((t, k, z0, y0, x0, zt)); splits.append(split)
                    got += 1
    return xs, ys, conds, metas, splits


def _save(out_pairs, parts, t0, name):
    xs, ys, conds, metas, splits = parts
    out_pairs.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pairs.with_suffix(".tmp.npz")          # write then rename: a crash never leaves a half file
    np.savez(tmp, name=name, n=N, x=np.stack(xs), y=np.stack(ys), cond=np.stack(conds),
             meta=np.array(metas, dtype=np.int32), split=np.array(splits))
    tmp.rename(out_pairs)
    print(f"    {len(xs)} pairs ({splits.count('train')} train / {splits.count('val')} val) "
          f"-> {out_pairs.parent.name}/{out_pairs.name}  [{(time.time() - t0) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--all_k", action="store_true", help="every horizon 1..24 scans instead of 1,3,6,12,24")
    ap.add_argument("--out_dir", default="pairs", help="subfolder of outputs/stage4/")
    ap.add_argument("--holdout", default=None, help="only the TRAINING experiments of this split (snowlib/splits.py)")
    a = ap.parse_args()
    if a.all_k:
        K = list(range(1, 25))
    PAIRS_DIR = a.out_dir
    names = a.names or ALL
    if a.holdout is not None:
        from snowlib.splits import is_heldout
        names = [n for n in names if not is_heldout(n, a.holdout)]
    for nm in names:
        process(nm)
