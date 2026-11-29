"""Stage 4, step 7: a WIDER-CONTEXT channel for every existing pair (improvement #1).

Why: a 64³ cube is only 0.54 mm. Under a strong gradient, ice moves in and out of it from its surroundings (in
Stage 5 even copying has a large ice-amount error on RG_light_grad_100_8). The model cannot predict what it cannot
see, so we also show it the 128³ (1.1 mm) neighbourhood of the 'now' cube, centred on it, 2x downsampled to 64³
(each coarse voxel = number of ice voxels among its 2x2x2 fine voxels, 0..8). Outside the sample: 0.

Reads straight from zarr with 16 threads (blosc decompression releases the GIL), so experiments need not be loaded
whole. Writes outputs/stage4/pairs_ctx/<exp>.npz with ctx (N, 64, 64, 64) uint8, aligned with pairs/<exp>.npz.

    python stage4_conditional/07_add_context.py [names...]   (~1-3 min per experiment)
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.dataset import open_experiment

PAIRS = ROOT / "outputs/stage4/pairs"
OUT = ROOT / "outputs/stage4/pairs_ctx"
OUT.mkdir(parents=True, exist_ok=True)
N, M = 64, 32          # cube size, margin on each side -> 128³ window


def context(a, t, z0, y0, x0):
    T, Z, Y, X = a.shape
    lo = np.array([z0 - M, y0 - M, x0 - M]); hi = lo + N + 2 * M
    clo, chi = np.maximum(lo, 0), np.minimum(hi, [Z - 1, Y, X])      # z = Z-1 (top layer) is often empty: skip
    win = np.zeros((N + 2 * M,) * 3, np.uint8)
    part = a[t, clo[0]:chi[0], clo[1]:chi[1], clo[2]:chi[2]]
    win[clo[0] - lo[0]:chi[0] - lo[0], clo[1] - lo[1]:chi[1] - lo[1], clo[2] - lo[2]:chi[2] - lo[2]] = part
    return win.reshape(N, 2, N, 2, N, 2).sum((1, 3, 5)).astype(np.uint8)


only = set(sys.argv[1:])                               # optional: experiment names to process
for shard in sorted(PAIRS.glob("*.npz")):
    if ".tmp" in shard.name or (only and shard.stem not in only):
        continue
    out = OUT / shard.name
    if out.exists():
        print(f"[skip] {shard.stem}"); continue
    t0 = time.time()
    meta = np.load(shard)["meta"]                       # (t, k, z0, y0, x0, zt)
    a = open_experiment(shard.stem)
    with ThreadPoolExecutor(16) as ex:
        ctx = np.stack(list(ex.map(lambda m: context(a, int(m[0]), int(m[2]), int(m[3]), int(m[4])), meta)))
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ctx=ctx)
    tmp.rename(out)
    print(f"{shard.stem}: {len(ctx)} context cubes, mean ice {ctx.mean() / 8:.3f}  [{(time.time() - t0) / 60:.1f} min]",
          flush=True)
