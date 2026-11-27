"""Stage 3, step 1: SEE the forward process. No training, just the noise schedule applied to real snow.

Makes outputs/stage3/forward_process.png:
  top:    alpha_bar(t) for the cosine and linear schedules = how much of the original snow is left at step t
  rows:   one real cube buried in more and more noise (middle slice), and 'noisy > 0' (what you'd guess
          the ice is if you just thresholded) -- the structure is unrecoverable by thresholding long
          before t = 1000, which is why we need a learned denoiser.

    python stage3_diffusion/01_forward_diffusion.py
"""
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.diffusion import Diffusion, to_signed
from snowlib.torch_data import CubePairs

out = ROOT / "outputs" / "stage3"
out.mkdir(parents=True, exist_ok=True)
data = ROOT / "outputs" / "stage2" / "DF_light_grad_10_3" / "patches_k6_n64.npz"

cos, lin = Diffusion(schedule="cosine", device="cpu"), Diffusion(schedule="linear", device="cpu")
x0 = to_signed(CubePairs(data, "val")[3][0])[None]        # (1, 1, 64, 64, 64), values -1/+1
steps = [0, 50, 100, 200, 300, 500, 700, 999]
torch.manual_seed(0)
eps = torch.randn_like(x0)                                 # same noise for every t, so only the amount changes

fig = plt.figure(figsize=(2.1 * len(steps), 8.3))
ax0 = fig.add_subplot(3, 1, 1)
ax0.plot(cos.alpha_bar, label="cosine schedule (used)"); ax0.plot(lin.alpha_bar, "--", label="linear schedule")
ax0.set_xlabel("diffusion step t"); ax0.set_ylabel("alpha_bar(t)")
ax0.set_title("share of the original signal left at step t  (x_t = √ᾱ·snow + √(1−ᾱ)·noise)", fontsize=10)
ax0.legend()
c = x0.shape[-1] // 2
for j, t in enumerate(steps):
    xt, _ = cos.q_sample(x0, torch.tensor([t]), eps)
    a = fig.add_subplot(3, len(steps), len(steps) + j + 1)
    a.imshow(xt[0, 0, c], cmap="gray", vmin=-2, vmax=2); a.axis("off")
    a.set_title(f"t={t}\nᾱ={cos.alpha_bar[t]:.2f}", fontsize=9)
    b = fig.add_subplot(3, len(steps), 2 * len(steps) + j + 1)
    b.imshow(xt[0, 0, c] > 0, cmap="gray"); b.axis("off")
fig.text(0.01, 0.48, "noisy cube x_t", rotation=90, fontsize=10)
fig.text(0.01, 0.13, "x_t > 0", rotation=90, fontsize=10)
fig.tight_layout(rect=(0.02, 0, 1, 1))
fig.savefig(out / "forward_process.png", dpi=110)
print(f"saved {out / 'forward_process.png'}")
