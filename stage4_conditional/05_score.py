"""Stage 4, step 5: ONE score for a conditional diffusion model, used by the improvement loop to decide 'better'.

Uses ONLY the validation side of the TRAINING experiments -- never the held-out −8 °C runs (that is the Stage 5 test;
tuning on it would be cheating).

  A. accuracy vs the real future, 96 cubes = 16 experiments x Δt {4, 24, 96 h} x 2 cubes, full 1000-step sampler:
       iou_gain        = IoU(sample, truth) - IoU(copy of input, truth)       (> 0: better than 'nothing changes')
       ssa_err         = |surface(sample) / surface(truth) - 1|
       ice_frac_err    = |ice fraction(sample) - ice fraction(truth)|
       change_recall   = share of truly-changed voxels the sample got right
     composite = mean(iou_gain) - mean(ssa_err) - mean(ice_frac_err)          (higher = better)
  B. physics consistency, the demo test: the same 16 first-scan cubes of DF_light_iso_3 and of RG_light_grad_10_3,
     predicted 96 h ahead at -3 °C and -17 °C, for 0 and 100 K/m. Colder must keep MORE surface (it changes less
     in every real experiment) -> 4 checks, reported as how many pass and the margins.

    python stage4_conditional/05_score.py --run outputs/stage4/diffusion_holdout-8 --guidance 1 --out outputs/stage4/improve/C0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.conditional import CondDiffusion
from snowlib.dataset import Experiment
from snowlib.metrics import surface_per_ice_voxel
from snowlib.splits import is_heldout
from snowlib.torch_data import CondPairs

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--guidance", type=float, nargs="*", default=None, help="fixed guidance values (default 1.0 unless --schedule)")
p.add_argument("--schedule", default=None, help="also score a per-Δt guidance schedule (json from 08_tune_guidance.py)")
p.add_argument("--out", required=True)
p.add_argument("--batch", type=int, default=32, help="samples per GPU pass (CFG doubles it internally)")
p.add_argument("--quick", action="store_true", help="smoke test: few cubes, 20-step sampler")
args = p.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
run = Path(args.run)
ckpt = run / "best.pt"

ck_args = torch.load(ckpt, map_location="cpu")["args"]
holdout = ck_args["holdout"]
ctx_dir = ROOT / "outputs/stage4/pairs_ctx" if ck_args.get("context") else None
shards = [s for s in sorted((ROOT / "outputs/stage4/pairs").glob("*.npz"))
          if not is_heldout(s.stem, holdout)]
val = CondPairs(shards, "val", ctx_dir=ctx_dir)
rng = np.random.default_rng(0)
KS = [1, 6, 24]
idx = []
for name in np.unique(val.names):
    for k in KS:
        cand = np.where((val.names == name) & (val.meta[:, 1] == k))[0]
        idx += list(rng.choice(cand, 1 if args.quick else 2, replace=False))
if args.quick:
    idx = idx[:8]
steps = 20 if args.quick else 0


def batches(items, bs):
    for i in range(0, len(items), bs):
        yield items[i:i + bs]


results = {"run": str(run), "holdout": holdout, "n_cubes": len(idx), "by_guidance": {}}
if args.guidance is None:
    args.guidance = [] if args.schedule else [1.0]
settings = [(str(w), w) for w in args.guidance]
if args.schedule:
    settings.append(("sched", json.load(open(args.schedule))))
for label, w in settings:
    sampler = CondDiffusion(ckpt, guidance=w)
    bs = args.batch // (2 if sampler.cfg else 1)
    rows = []
    for bi in batches(idx, bs):
        x, y, c, *ctx = (torch.stack(v) for v in zip(*[val[i] for i in bi]))
        samp = sampler.sample(x, c, n=1, steps=steps, ctx=ctx[0] if ctx else None).cpu().numpy()
        for j, i in enumerate(bi):
            xi, yi, si = x[j, 0].numpy() > 0, y[j, 0].numpy() > 0, samp[j]
            ch = xi != yi
            iou = lambda a: (a & yi).sum() / max((a | yi).sum(), 1)
            rows.append({"k": int(val.meta[i, 1]), "iou_gain": iou(si) - iou(xi),
                         "ssa_err": abs(surface_per_ice_voxel(si) / surface_per_ice_voxel(yi) - 1),
                         "ice_frac_err": abs(si.mean() - yi.mean()),
                         "change_recall": (si[ch] == yi[ch]).mean() if ch.any() else np.nan})
    R = {key: float(np.nanmean([r[key] for r in rows])) for key in ("iou_gain", "ssa_err", "ice_frac_err", "change_recall")}
    R["by_dt"] = {f"{4 * k}h": {key: float(np.nanmean([r[key] for r in rows if r["k"] == k]))
                                for key in ("iou_gain", "ssa_err", "ice_frac_err")} for k in KS}
    R["composite"] = R["iou_gain"] - R["ssa_err"] - R["ice_frac_err"]

    # ---- B. physics consistency --------------------------------------------------------------------
    checks = []
    for src in ("DF_light_iso_3", "RG_light_grad_10_3"):
        ds = CondPairs([ROOT / f"outputs/stage4/pairs/{src}.npz"], "val", ctx_dir=ctx_dir)
        t0 = np.where(ds.meta[:, 0] == 0)[0]
        t0 = t0[np.unique(ds.meta[t0, 2:5], axis=0, return_index=True)[1]][: (4 if args.quick else 16)]
        x = torch.stack([ds[i][0] for i in t0])
        cx = torch.stack([ds[i][3] for i in t0]) if ctx_dir else None
        for g in (0, 100):
            surf = {}
            for T in (-3, -17):
                c = torch.from_numpy(Experiment("x", "DF", "light", g, T).cond_vector(96.0)).repeat(len(x), 1)
                s_ = []
                for bi in batches(list(range(len(x))), bs):
                    s_ += [surface_per_ice_voxel(v) for v in sampler.sample(
                        x[bi], c[bi], n=1, steps=steps, ctx=cx[bi] if cx is not None else None).cpu().numpy()]
                surf[T] = float(np.nanmean(s_))
            checks.append({"snow": src, "grad": g, "surface_-3": surf[-3], "surface_-17": surf[-17],
                           "margin": surf[-17] - surf[-3], "ok": surf[-17] > surf[-3]})
    R["consistency"] = checks
    R["consistency_pass"] = int(sum(ch["ok"] for ch in checks))
    R["guidance_value"] = w
    results["by_guidance"][label] = R
    print(f"[{run.name} w={label}] composite {R['composite']:+.4f}  iou_gain {R['iou_gain']:+.4f}  ssa_err {R['ssa_err']:.3f}"
          f"  ice_err {R['ice_frac_err']:.4f}  change_recall {R['change_recall']:.3f}  consistency {R['consistency_pass']}/4",
          flush=True)
    for kk, v in R["by_dt"].items():
        print(f"     {kk:>4}: iou_gain {v['iou_gain']:+.4f}  ssa_err {v['ssa_err']:.3f}  ice_err {v['ice_frac_err']:.4f}", flush=True)
    for ch in checks:
        print(f"     {ch['snow']:20s} {ch['grad']:3d} K/m: surface -3 °C {ch['surface_-3']:.3f}  -17 °C {ch['surface_-17']:.3f}"
              f"  {'OK' if ch['ok'] else 'WRONG ORDER'}", flush=True)
json.dump(results, open(out / "score.json", "w"), indent=1)
print(f"saved {out / 'score.json'}")
