"""Stage 2, step 3: train the 3D U-Net to predict the snow k scans ahead.

The training loop in four lines:
    logits = model(x)                       # forward: a score per voxel
    loss   = BCE(logits, y)                 # how wrong: binary cross-entropy vs. the real future (0/1)
    loss.backward()                         # gradients: how each weight should change to reduce the loss
    optimizer.step()                        # update the weights a little

Every --eval_every steps we measure the loss on the VALIDATION cubes (never trained on) and keep the
checkpoint with the lowest validation loss. Writes to outputs/stage2/<experiment>/run_k<k>/.

    python stage2_baseline/03_train.py DF_light_grad_10_3 --k 6        (~15 min on the H100)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.models import UNet3D, n_params
from snowlib.torch_data import CubePairs

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--k", type=int, default=6)
p.add_argument("--n", type=int, default=64)
p.add_argument("--steps", type=int, default=6000)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--eval_every", type=int, default=250)
args = p.parse_args()

torch.manual_seed(0)
dev = "cuda"
exp_dir = ROOT / "outputs" / "stage2" / args.name
run = exp_dir / f"run_k{args.k}"
run.mkdir(parents=True, exist_ok=True)
data = exp_dir / f"patches_k{args.k}_n{args.n}.npz"

train_ds = CubePairs(data, "train", augment=True)
val_ds = CubePairs(data, "val")
train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=8, drop_last=True, persistent_workers=True)
val_dl = DataLoader(val_ds, 32, num_workers=8)
print(f"train {len(train_ds)} pairs, val {len(val_ds)} pairs")

model = UNet3D().to(dev)
print(f"model: {n_params(model) / 1e6:.2f} M parameters")
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)


@torch.no_grad()
def evaluate():
    """Validation loss + ice IoU of the thresholded prediction, and the same for 'copy the input'."""
    model.eval()
    tot = {"bce": 0.0, "inter": 0.0, "union": 0.0, "id_inter": 0.0, "id_union": 0.0}
    for x, y in val_dl:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        tot["bce"] += F.binary_cross_entropy_with_logits(logits.float(), y, reduction="sum").item()
        pred = logits > 0
        tot["inter"] += (pred & (y > 0)).sum().item(); tot["union"] += (pred | (y > 0)).sum().item()
        tot["id_inter"] += ((x > 0) & (y > 0)).sum().item(); tot["id_union"] += ((x > 0) | (y > 0)).sum().item()
    model.train()
    nvox = len(val_ds) * args.n ** 3
    return {"val_bce": tot["bce"] / nvox, "val_iou": tot["inter"] / tot["union"],
            "copy_iou": tot["id_inter"] / tot["id_union"]}


log, best, step, t0 = [], float("inf"), 0, time.time()
running = []
while step < args.steps:
    for x, y in train_dl:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):      # half-precision maths: ~2x faster
            logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        running.append(loss.item()); step += 1

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate()
            row = {"step": step, "train_bce": float(np.mean(running)), **ev, "minutes": (time.time() - t0) / 60}
            running = []
            log.append(row)
            tag = ""
            if ev["val_bce"] < best:
                best = ev["val_bce"]
                torch.save({"model": model.state_dict(), "args": vars(args), "step": step}, run / "best.pt")
                tag = "  *best*"
            print(f"step {step:5d}  train {row['train_bce']:.4f}  val {ev['val_bce']:.4f}  "
                  f"val IoU {ev['val_iou']:.3f} (copy-input IoU {ev['copy_iou']:.3f})  "
                  f"{row['minutes']:.1f} min{tag}", flush=True)
        if step >= args.steps:
            break

df = pd.DataFrame(log)
df.to_csv(run / "train_log.csv", index=False)
json.dump(vars(args), open(run / "args.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(df.step, df.train_bce, label="train"); ax[0].plot(df.step, df.val_bce, label="validation")
ax[0].set_xlabel("step"); ax[0].set_ylabel("BCE loss"); ax[0].set_title("loss (lower = better)"); ax[0].legend()
ax[1].plot(df.step, df.val_iou, label="U-Net"); ax[1].axhline(df.copy_iou.iloc[0], color="gray", ls="--", label="copy input")
ax[1].set_xlabel("step"); ax[1].set_ylabel("ice IoU vs. real future"); ax[1].set_title("validation IoU (higher = better)")
ax[1].legend()
fig.tight_layout(); fig.savefig(run / "training_curves.png", dpi=110)
print(f"done; best val BCE {best:.4f}; saved to {run}")
