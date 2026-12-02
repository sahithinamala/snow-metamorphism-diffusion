"""Stage 4, step 2: train a CONDITIONAL model on all (non-held-out) experiments.

    --kind diffusion   conditional DDPM (v-prediction). The network sees
                         [noisy future cube, snow now]  as 2 input channels
                         [temperature, gradient, Δt]     as a vector added to the noise-level embedding
                       Sampling then generates 'this snow, Δt later, under these conditions' -- sharp, and
                       different every time (several plausible futures).
    --kind unet        deterministic baseline with the SAME network shape: [snow now] + conditions -> ice
                       probability, trained with BCE (Stage 2's approach, now conditioned). Fair comparison.

    --holdout -8       leave out every experiment at -8 °C completely (Stage 5 tests on them).

Validation = the val side (x >= 864) of the TRAINING experiments, i.e. same conditions, unseen snow.

    python stage4_conditional/02_train.py --kind diffusion --holdout -8   (~2.5 h)
    python stage4_conditional/02_train.py --kind unet      --holdout -8   (~30 min)
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.splits import is_heldout, tag
from snowlib.diffusion import Diffusion, to_signed
from snowlib.conditional import build_model, cond_features, ctx_signed
from snowlib.models import n_params
from snowlib.torch_data import CondPairs

p = argparse.ArgumentParser()
p.add_argument("--kind", choices=["diffusion", "unet"], required=True)
p.add_argument("--holdout", default="-8", help="held-out split (snowlib/splits.py): a temperature like -8, or grad:40, type:FC")
p.add_argument("--steps", type=int, default=None, help="default: 30000 diffusion, 10000 unet")
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr", type=float, default=None, help="default: 2e-4 diffusion, 1e-3 unet")
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--ch", default="32,64,128,256")
# --- Stage 4 v2 improvements (defaults = the original v1 model) ---
p.add_argument("--film", action="store_true", help="FiLM / adaptive-GroupNorm conditioning instead of additive")
p.add_argument("--cond_v", type=int, default=1, choices=[1, 2], help="condition features (snowlib/conditional.py)")
p.add_argument("--cfg_drop", type=float, default=0.0, help="classifier-free guidance: share of samples whose "
               "snow-now channel and conditions are hidden during training (diffusion only)")
p.add_argument("--oversample_long", action="store_true", help="sample long horizons more often (weight ∝ √k)")
p.add_argument("--context", action="store_true", help="extra input channel: 2x-downsampled 128³ neighbourhood "
               "(needs outputs/stage4/pairs_ctx from 07_add_context.py; diffusion only)")
p.add_argument("--physics_cal", default=None, help="PHYSICS-GUIDED diffusion: extra input channel = the physics "
               "prediction (blur+threshold coarsening, rate from this calibration json, fitted without the held-out "
               "experiments). The network learns the correction to physics.")
p.add_argument("--pairs_dir", default="pairs", help="training pairs folder under outputs/stage4/ (pairs_allk = "
               "all 24 horizons from 01_make_pairs.py --all_k). Scoring and Stage 5 always use pairs/.")
p.add_argument("--init_from", default=None, help="warm start: copy weights from this checkpoint (model + EMA); "
               "input channels that are new (e.g. context) start at zero, so the start equals the parent model")
p.add_argument("--run_name", default=None, help="output folder under outputs/stage4/ (default <kind>_holdout<T>)")
args = p.parse_args()
args.steps = args.steps or (30000 if args.kind == "diffusion" else 10000)
args.lr = args.lr or (2e-4 if args.kind == "diffusion" else 1e-3)
ch = tuple(int(c) for c in args.ch.split(","))
args.physics_coef = None
if args.physics_cal:                                   # coefficients go into args -> saved in every checkpoint,
    _cal = json.load(open(args.physics_cal))          # so the sampler rebuilds the same physics channel later
    if str(_cal.get("holdout")) != str(args.holdout):
        raise ValueError(f"physics calibration was fitted with holdout {_cal.get('holdout')}, not {args.holdout}")
    args.physics_coef = [float(v) for v in _cal["coef"]]

shard_dir = ROOT / "outputs/stage4" / args.pairs_dir
shards = sorted(s for s in shard_dir.glob("*.npz") if ".tmp" not in s.name)
train_shards = [s for s in shards if not is_heldout(s.stem, args.holdout)]
held = [s.stem for s in shards if s not in train_shards]
print(f"training experiments ({len(train_shards)}): {[s.stem for s in train_shards]}")
print(f"held out ({len(held)}): {held}")
run = ROOT / "outputs/stage4" / (args.run_name or f"{args.kind}_holdout{tag(args.holdout)}")
run.mkdir(parents=True, exist_ok=True)
json.dump({**vars(args), "train_experiments": [s.stem for s in train_shards], "held_out": held},
          open(run / "args.json", "w"), indent=1)

ctx_dir = ROOT / "outputs/stage4/pairs_ctx" if args.context else None
train_ds = CondPairs(train_shards, "train", augment=True, ctx_dir=ctx_dir, physics_coef=args.physics_coef)
val_ds = CondPairs(train_shards, "val", ctx_dir=ctx_dir, physics_coef=args.physics_coef)
if args.oversample_long:   # weak spot of v1 = long horizons -> show them more often (k = 1..24 scans -> weight 1..4.9)
    w = torch.from_numpy(np.sqrt(train_ds.meta[:, 1].astype(np.float64)))
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(train_ds), replacement=True)
    dl = DataLoader(train_ds, args.batch, sampler=sampler, num_workers=16 if args.physics_coef else 8, drop_last=True, persistent_workers=True)
else:
    dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=16 if args.physics_coef else 8, drop_last=True, persistent_workers=True)
print(f"train pairs {len(train_ds)}, val pairs {len(val_ds)}")

torch.manual_seed(0)
model = build_model(vars(args)).cuda()
if args.kind == "diffusion":
    diff = Diffusion(T=1000, schedule="cosine", pred="v")
if args.init_from:
    parent = torch.load(args.init_from, map_location="cuda")
    own = model.state_dict()
    for key, val in parent["ema"].items():                   # start from the parent's (smoother) EMA weights
        if key not in own:
            print(f"  warm start: {key} not in this model, skipped"); continue
        if own[key].shape == val.shape:
            own[key] = val
        elif own[key].dim() == val.dim() and own[key].shape[0] == val.shape[0] and own[key].shape[2:] == val.shape[2:]:
            own[key] = torch.zeros_like(own[key])             # first conv with a new input channel
            own[key][:, :val.shape[1]] = val
            print(f"  warm start: {key} {tuple(val.shape)} -> {tuple(own[key].shape)} (new channel = 0)")
        else:
            print(f"  warm start: {key} shape {tuple(val.shape)} != {tuple(own[key].shape)}, kept random init")
    if model.c_mlp is not None and not any(k.startswith("c_mlp") for k in parent["ema"]):
        # parent had no conditions (Stage 3 unconditional prior): new condition branch starts at exactly zero,
        # so at step 0 the model = the parent
        own["c_mlp.2.weight"].zero_(); own["c_mlp.2.bias"].zero_()
        print("  warm start: parent is unconditional -> condition branch initialised to output 0")
    model.load_state_dict(own)
    print(f"warm start from {args.init_from} (step {parent['step']})")
ema = copy.deepcopy(model).eval().requires_grad_(False)
print(f"model: {n_params(model) / 1e6:.1f} M parameters")
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4 if args.kind == "unet" else 0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500))


def split_extra(extra):
    """loader items are (x, y, c, [ctx], [physics]) -> (ctx or None, physics or None)."""
    extra = list(extra)
    phys = extra.pop() if args.physics_coef else None
    return (extra[0] if extra else None), phys


def step_loss(net, x, y, c, ctx=None, train=False, phys=None):
    """x = snow now, y = snow later (0/1), c = conditions as stored (B, 3), ctx = context counts (or None),
    phys = physics prediction of the future (0/1, or None)."""
    c = cond_features(c, args.cond_v)
    if args.kind == "diffusion":
        x_s = to_signed(x)
        if ctx is not None:
            x_s = torch.cat([x_s, ctx_signed(ctx)], 1)
        if phys is not None:                        # physics-guided: physics prediction as one more channel
            x_s = torch.cat([x_s, to_signed(phys)], 1)
        if train and args.cfg_drop > 0:             # classifier-free guidance: hide snow-now + conditions
            drop = torch.rand(len(x), device=x.device) < args.cfg_drop
            x_s = torch.where(drop[:, None, None, None, None], torch.zeros_like(x_s), x_s)
            c = torch.where(drop[:, None], torch.zeros_like(c), c)
        denoiser = lambda xt, t: net(torch.cat([xt, x_s], 1), t, c)   # glue the snow-now channel on
        return diff.loss(denoiser, to_signed(y))
    t0 = torch.zeros(len(x), dtype=torch.long, device=x.device)       # unet: no noise level, always 0
    return F.binary_cross_entropy_with_logits(net(x, t0, c).float(), y)


g = torch.Generator().manual_seed(1)
val_idx = torch.randperm(len(val_ds), generator=g)[:512].tolist()


# the 512 validation items are built ONCE (with physics they take ~15 s to compute)
val_batches = [[torch.stack(b) for b in zip(*[val_ds[i] for i in val_idx[s:s + 32]])]
               for s in range(0, len(val_idx), 32)]


@torch.no_grad()
def validate(net):
    torch.manual_seed(1234)          # same noise levels / noise every time -> comparable numbers
    tot = 0.0
    for x, y, c, *extra in val_batches:
        ctx, phys = split_extra(extra)
        x, y, c = x.cuda(), y.cuda(), c.cuda()
        ctx = ctx.cuda() if ctx is not None else None
        phys = phys.cuda() if phys is not None else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot += step_loss(net, x, y, c, ctx, phys=phys).item() * len(x)
    return tot / len(val_idx)


log, step, running, best, t_start = [], 0, [], float("inf"), time.time()
while step < args.steps:
    for x, y, c, *extra in dl:
        x, y, c = x.cuda(non_blocking=True), y.cuda(non_blocking=True), c.cuda(non_blocking=True)
        ctx, phys = split_extra(extra)
        ctx = ctx.cuda(non_blocking=True) if ctx is not None else None
        phys = phys.cuda(non_blocking=True) if phys is not None else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = step_loss(model, x, y, c, ctx, train=True, phys=phys)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        running.append(loss.item()); step += 1
        if step % args.eval_every == 0 or step == args.steps:
            v = validate(ema)
            row = {"step": step, "train_loss": float(np.mean(running)), "val_loss_ema": v,
                   "minutes": (time.time() - t_start) / 60}
            running = []; log.append(row)
            tag = ""
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "step": step, "args": vars(args)},
                       run / "last.pt")
            if v < best:
                best = v; tag = " *best*"
                torch.save({"ema": ema.state_dict(), "step": step, "args": vars(args)}, run / "best.pt")
            print(f"step {step:6d}  train {row['train_loss']:.4f}  val(EMA) {v:.4f}  {row['minutes']:.1f} min{tag}",
                  flush=True)
        if step >= args.steps:
            break
pd.DataFrame(log).to_csv(run / "train_log.csv", index=False)
print(f"done -> {run}")
