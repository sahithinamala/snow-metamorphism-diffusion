"""Stage 4, step 8: tune the guidance strength SEPARATELY for each prediction time Δt (improvement #2).

Why: one fixed w trades 'follow the input' against 'dare to change' the same way at every Δt. Stage 5 showed the
models over-predict change on slowly changing snow (short horizons, cold DF snow: worse than copying), while long
horizons benefited from strong guidance. So pick w per Δt.

Validation only (training experiments, val side): 16 experiments x 5 horizons x 2 cubes = 160 cubes, full sampler.
For each w and Δt: composite = iou_gain - ssa_err - ice_frac_err (as in 05_score.py). Best w per Δt -> schedule.

Writes <out>/schedule.json ({"4": w, "12": w, ...}) and <out>/tune.csv.

    python stage4_conditional/08_tune_guidance.py --run outputs/stage4/diffusion_v2_long --out outputs/stage4/improve2/tune_C3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.conditional import CondDiffusion
from snowlib.dataset import Experiment
from snowlib.metrics import surface_per_ice_voxel
from snowlib.torch_data import CondPairs

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--w", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0])
p.add_argument("--per", type=int, default=2, help="cubes per (experiment, Δt)")
p.add_argument("--out", required=True)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--quick", action="store_true")
args = p.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
ckpt = Path(args.run) / "best.pt"
ck_args = torch.load(ckpt, map_location="cpu")["args"]
ctx_dir = ROOT / "outputs/stage4/pairs_ctx" if ck_args.get("context") else None
shards = [s for s in sorted((ROOT / "outputs/stage4/pairs").glob("*.npz"))
          if ".tmp" not in s.name and Experiment.from_name(s.stem).mean_temp_C != ck_args["holdout"]]
val = CondPairs(shards, "val", ctx_dir=ctx_dir)
rng = np.random.default_rng(1)          # different cubes from 05_score.py (seed 0): tune and score on separate sets
KS = sorted(np.unique(val.meta[:, 1]).tolist())
idx = [int(i) for name in np.unique(val.names) for k in KS
       for i in rng.choice(np.where((val.names == name) & (val.meta[:, 1] == k))[0], args.per, replace=False)]
if args.quick:
    idx, args.w = idx[:10], args.w[:2]

rows = []
for w in args.w:
    sampler = CondDiffusion(ckpt, guidance=w)
    bs = args.batch // (2 if sampler.cfg else 1)
    for b in range(0, len(idx), bs):
        bi = idx[b:b + bs]
        x, y, c, *ctx = (torch.stack(v) for v in zip(*[val[i] for i in bi]))
        samp = sampler.sample(x, c, n=1, steps=20 if args.quick else 0, ctx=ctx[0] if ctx else None).cpu().numpy()
        for j, i in enumerate(bi):
            xi, yi, si = x[j, 0].numpy() > 0, y[j, 0].numpy() > 0, samp[j]
            iou = lambda a: (a & yi).sum() / max((a | yi).sum(), 1)
            rows.append({"w": w, "dt_h": 4 * int(val.meta[i, 1]), "iou_gain": iou(si) - iou(xi),
                         "ssa_err": abs(surface_per_ice_voxel(si) / surface_per_ice_voxel(yi) - 1),
                         "ice_frac_err": abs(si.mean() - yi.mean())})
    print(f"  w={w} done", flush=True)

df = pd.DataFrame(rows)
df["composite"] = df.iou_gain - df.ssa_err - df.ice_frac_err
tab = df.groupby(["dt_h", "w"])[["composite", "iou_gain", "ssa_err", "ice_frac_err"]].mean()
tab.to_csv(out / "tune.csv")
print(tab.round(4).to_string())
best = tab.composite.groupby(level=0).idxmax()
schedule = {str(int(dt)): float(w) for dt, (_, w) in best.items()}
json.dump(schedule, open(out / "schedule.json", "w"), indent=1)
print(f"\nguidance schedule (best w per Δt): {schedule}  -> {out / 'schedule.json'}")
