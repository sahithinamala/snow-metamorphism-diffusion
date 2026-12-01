"""Stage 3, step 2: train the denoiser (unconditional: it learns what snow looks like, nothing more).

One training step:
    x0       = a batch of real snow cubes, scaled to -1/+1
    t        = a random noise level per cube (0..999)
    x_t, eps = forward-noise x0 to level t, remembering the exact noise eps that was used
    loss     = mean squared error between eps and model(x_t, t)
That's it -- the model just learns to spot the noise. (--pred v: it predicts v = sqrt(ab)*eps - sqrt(1-ab)*x0
instead, which is numerically stable at every noise level; see snowlib/diffusion.py. Default since run 1 with eps
generated 2.4x too much ice.) Sampling (03_sample.py) turns that skill into generation.

Also tracked: the validation loss split by noise level. Low t (little noise) is easy -> tiny loss; high t is hard.

EMA: besides the trained weights we keep an Exponential Moving Average of them
(ema = 0.999 * ema + 0.001 * weights after every step). It smooths out step-to-step jitter, and sampling
with EMA weights gives clearly cleaner results. Standard in every diffusion model.

    python stage3_diffusion/02_train_ddpm.py      (~45 min on the H100)
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.diffusion import Diffusion, to_signed
from snowlib.models import DenoiserUNet3D, n_params
from snowlib.torch_data import Cubes

p = argparse.ArgumentParser()
p.add_argument("--data", default=str(ROOT / "outputs/stage2/DF_light_grad_10_3/patches_k6_n64.npz"))
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--pred", choices=["eps", "v"], default="v",
               help="what the network predicts: the noise (eps, original DDPM) or v (stable at all noise levels)")
p.add_argument("--out", default=None, help="default: outputs/stage3/ddpm_uncond_<pred>")
p.add_argument("--ch", default="32,64,128,128", help="channels per level (Stage 3 v2 / Stage 4 use 32,64,128,256)")
p.add_argument("--film", action="store_true", help="FiLM blocks, as in the Stage 4 v2 models (lets them warm-start from this one)")
args = p.parse_args()

torch.manual_seed(0)
out = Path(args.out or ROOT / f"outputs/stage3/ddpm_uncond_{args.pred}"); out.mkdir(parents=True, exist_ok=True)
train_ds, val_ds = Cubes(args.data, "train", augment=True), Cubes(args.data, "val")
dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=8, drop_last=True, persistent_workers=True)
print(f"train {len(train_ds)} real cubes, val {len(val_ds)}")

diff = Diffusion(T=1000, schedule="cosine", pred=args.pred)
model = DenoiserUNet3D(ch=tuple(int(c) for c in args.ch.split(",")), film=args.film).cuda()
ema = copy.deepcopy(model).eval().requires_grad_(False)
print(f"denoiser: {n_params(model) / 1e6:.2f} M parameters")
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
warmup = lambda s: min(1.0, (s + 1) / 500)
sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup)

# fixed validation set: 256 cubes x 5 noise levels, same noise every time -> comparable numbers
g = torch.Generator().manual_seed(1)
val_idx = torch.randperm(len(val_ds), generator=g)[:256]
val_x0 = torch.stack([to_signed(val_ds[int(i)]) for i in val_idx])
T_LEVELS = [10, 100, 300, 600, 900]
val_eps = torch.randn(val_x0.shape, generator=g)


@torch.no_grad()
def val_loss_by_t(net):
    res = {}
    for tl in T_LEVELS:
        tot = 0.0
        for s in range(0, len(val_x0), 32):
            x0, eps = val_x0[s:s + 32].cuda(), val_eps[s:s + 32].cuda()
            t = torch.full((len(x0),), tl, device="cuda", dtype=torch.long)
            xt, _ = diff.q_sample(x0, t, eps)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tot += torch.mean((diff.target(x0, eps, t) - net(xt, t).float()) ** 2).item() * len(x0)
        res[f"val_t{tl}"] = tot / len(val_x0)
    return res


log, step, running, t0 = [], 0, [], time.time()
while step < args.steps:
    for x in dl:
        x0 = to_signed(x.cuda(non_blocking=True))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = diff.loss(model, x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        running.append(loss.item()); step += 1

        if step % args.eval_every == 0 or step == args.steps:
            row = {"step": step, "train_mse": float(np.mean(running)), **val_loss_by_t(ema),
                   "minutes": (time.time() - t0) / 60}
            running = []
            log.append(row)
            print(f"step {step:6d}  train {row['train_mse']:.4f}  val(EMA) by t: " +
                  " ".join(f"t{tl}={row[f'val_t{tl}']:.4f}" for tl in T_LEVELS) +
                  f"  {row['minutes']:.1f} min", flush=True)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "step": step, "args": vars(args)},
                       out / "last.pt")
        if step >= args.steps:
            break

df = pd.DataFrame(log)
df.to_csv(out / "train_log.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(df.step, df.train_mse); ax[0].set_yscale("log")
ax[0].set_xlabel("step"); ax[0].set_ylabel(f"MSE({args.pred}, predicted {args.pred})"); ax[0].set_title("training loss")
for tl in T_LEVELS:
    ax[1].plot(df.step, df[f"val_t{tl}"], label=f"t={tl}")
ax[1].set_yscale("log"); ax[1].set_xlabel("step"); ax[1].legend(fontsize=8)
ax[1].set_title("validation loss per noise level (EMA weights)")
fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=110)
print(f"done; saved to {out}")
