"""Stage 3 v2, data: real snow cubes from ALL training experiments (README §14: "try ... all experiments").

The first unconditional model (Stage 3) only saw DF_light_grad_10_3. Here we collect every distinct 64³ cube
(both the 'now' and the 'future' cube of every Stage 4 pair) of the experiments that are NOT held out, so the
-8 °C test stays unseen even if this model is later used to warm-start a Stage 4 model.

Writes outputs/stage3/cubes_holdout<tag>.npz in the Stage 2 patch format (train_x/train_y/val_x/val_y), so
02_train_ddpm.py and 04_validate.py read it with --data unchanged.

    python stage3_diffusion/05_make_multi_cubes.py --holdout -8
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.splits import is_heldout, tag

p = argparse.ArgumentParser()
p.add_argument("--holdout", default="-8")
args = p.parse_args()
out = ROOT / f"outputs/stage3/cubes_holdout{tag(args.holdout)}.npz"

parts = {"train": [], "val": []}
for s in sorted((ROOT / "outputs/stage4/pairs").glob("*.npz")):
    if ".tmp" in s.name or is_heldout(s.stem, args.holdout):
        continue
    d = np.load(s)
    n = int(d["n"])
    for split in parts:
        m = d["split"] == split
        cubes = np.concatenate([d["x"][m], d["y"][m]])
        u = np.unique(cubes, axis=0)                       # the same 'now' cube appears once per Δt
        parts[split].append(u)
        print(f"{s.stem:22s} {split:5s} {len(cubes):6d} cubes -> {len(u):6d} distinct", flush=True)
tr, va = np.concatenate(parts["train"]), np.concatenate(parts["val"])
empty = np.zeros((0, tr.shape[1]), tr.dtype)
np.savez(out, train_x=tr, train_y=empty, val_x=va, val_y=empty, n=n,
         train_meta=np.zeros((len(tr), 1)), val_meta=np.zeros((len(va), 1)))
print(f"saved {out}: {len(tr)} train / {len(va)} val cubes")
