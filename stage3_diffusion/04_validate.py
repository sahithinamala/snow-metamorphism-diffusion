"""Stage 3, step 4: a RIGOROUS check that generated snow is realistic (beyond 3 histograms of 64 cubes).

Compares N generated cubes with N real validation cubes on:
  1. scalar descriptors + Kolmogorov-Smirnov tests: ice fraction, surface per ice voxel (∝ SSA), number of ice
     pieces, Euler number (connectivity: #pieces - #tunnels + #cavities). KS p > 0.05 = no detectable difference.
  2. two-point correlation S2(r) along z, y, x: probability that two voxels a distance r apart are both ice.
     S2(0) = ice fraction; how fast it decays = grain size; the tail = spacing. Standard for porous media.
  3. chord-length distributions along z, y, x: lengths of straight runs through ice (grain thickness) and air
     (pore size). Runs touching the cube border are excluded (their true length is unknown).
  4. a real-vs-fake CLASSIFIER: a small 3D CNN trained to tell them apart, tested on cubes it did not train on.
     Accuracy ≈ 0.5 means indistinguishable to it; near 1.0 means it found a systematic difference.
  5. memorisation: highest IoU of each generated cube with (a) ALL training cubes, (b) 1000 training cubes under
     every 3D shift (FFT cross-correlation, cyclic). Compared with the same numbers for real unseen cubes.

Outputs: <run>/validation/{validation.json, scalars.png, s2.png, chords.png}

    python stage3_diffusion/04_validate.py --run outputs/stage3/ddpm_uncond_v --n 512     (~40 min)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage, stats
from skimage import measure

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snowlib.diffusion import Diffusion
from snowlib.metrics import surface_per_ice_voxel
from snowlib.models import DenoiserUNet3D
from snowlib.torch_data import Cubes

p = argparse.ArgumentParser()
p.add_argument("--run", default=str(ROOT / "outputs/stage3/ddpm_uncond_v"))
p.add_argument("--data", default=str(ROOT / "outputs/stage2/DF_light_grad_10_3/patches_k6_n64.npz"))
p.add_argument("--n", type=int, default=512)
p.add_argument("--ddim_steps", type=int, default=0, help="0 = full 1000-step DDPM (the sampler used in 03_sample)")
p.add_argument("--batch", type=int, default=32)
args = p.parse_args()
run = Path(args.run)
out = run / "validation"; out.mkdir(parents=True, exist_ok=True)
AX = {"z": 0, "y": 1, "x": 2}

# ------------------------------------------------------------------ 0. generate + real cubes
gen_file = out / f"generated_{args.n}.npy"
if gen_file.exists():
    gen = np.load(gen_file)
    print(f"loaded {len(gen)} generated cubes")
else:
    ck = torch.load(run / "last.pt", map_location="cuda")
    a = ck["args"]
    model = DenoiserUNet3D(ch=tuple(int(c) for c in a.get("ch", "32,64,128,128").split(",")),
                           film=a.get("film", False)).cuda().eval()
    model.load_state_dict(ck["ema"])
    diff = Diffusion(pred=ck["args"].get("pred", "eps"))
    torch.manual_seed(2024)
    gen = []
    for b in range(0, args.n, args.batch):
        shape = (min(args.batch, args.n - b), 1, 64, 64, 64)
        x = diff.sample_fast(model, shape, steps=args.ddim_steps) if args.ddim_steps else diff.sample(model, shape)[0]
        gen.append((x > 0)[:, 0].cpu().numpy())
        print(f"  generated {b + shape[0]}/{args.n}", flush=True)
    gen = np.concatenate(gen)
    np.save(gen_file, gen)

rng = np.random.default_rng(0)
val = Cubes(args.data, "val")
real = np.stack([val[int(i)][0].numpy() > 0 for i in rng.choice(len(val), args.n, replace=False)])
train = Cubes(args.data, "train")
res = {"n": args.n, "sampler": f"ddim{args.ddim_steps}" if args.ddim_steps else "ddpm1000"}


# ------------------------------------------------------------------ 1. scalars + KS tests
def scalars(v):
    return {"ice_fraction": v.mean(), "surface_per_ice": surface_per_ice_voxel(v),
            "ice_pieces": ndimage.label(v)[1], "euler_number": measure.euler_number(v, connectivity=3)}


S = {k: {nm: np.array([scalars(v)[nm] for v in arr]) for nm in ("ice_fraction", "surface_per_ice", "ice_pieces", "euler_number")}
     for k, arr in (("real", real), ("generated", gen))}
res["scalars"] = {}
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
print("\nscalar descriptors        real mean±sd        generated mean±sd     KS stat   p-value")
for j, nm in enumerate(S["real"]):
    r, g = S["real"][nm], S["generated"][nm]
    r, g = r[np.isfinite(r)], g[np.isfinite(g)]
    ks = stats.ks_2samp(r, g)
    res["scalars"][nm] = {"real_mean": float(r.mean()), "real_sd": float(r.std()), "gen_mean": float(g.mean()),
                          "gen_sd": float(g.std()), "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue)}
    print(f"  {nm:18s} {r.mean():8.3f} ± {r.std():6.3f}    {g.mean():8.3f} ± {g.std():6.3f}    {ks.statistic:.3f}   {ks.pvalue:.2g}")
    bins = np.linspace(min(r.min(), g.min()), max(r.max(), g.max()), 30)
    ax[j].hist(r, bins, alpha=0.6, density=True, label="real"); ax[j].hist(g, bins, alpha=0.6, density=True, label="generated")
    ax[j].set_title(f"{nm}\nKS p = {ks.pvalue:.2g}", fontsize=10); ax[j].legend(fontsize=8)
fig.tight_layout(); fig.savefig(out / "scalars.png", dpi=110); plt.close(fig)


# ------------------------------------------------------------------ 2. two-point correlation
def s2(arr, axis, rmax=32):
    a = arr.astype(np.float32)
    ax_ = axis + 1                                       # arr is (N, z, y, x)
    L = a.shape[ax_]
    return np.array([np.mean(np.take(a, range(0, L - r), ax_) * np.take(a, range(r, L), ax_)) for r in range(rmax)])


res["s2"] = {}
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for j, (nm, axis) in enumerate(AX.items()):
    sr, sg = s2(real, axis), s2(gen, axis)
    res["s2"][nm] = {"real": sr.tolist(), "generated": sg.tolist(),
                     "max_abs_diff_normalised": float(np.max(np.abs(sr / sr[0] - sg / sg[0])))}
    ax[j].plot(sr / sr[0], "k-", lw=2, label="real"); ax[j].plot(sg / sg[0], "r--", lw=2, label="generated")
    ax[j].set_title(f"S2(r)/S2(0) along {nm}", fontsize=10); ax[j].set_xlabel("r (voxels, 8.5 µm)"); ax[j].legend()
fig.suptitle("two-point correlation: how fast 'ice here' stops predicting 'ice there' (grain size and spacing)")
fig.tight_layout(); fig.savefig(out / "s2.png", dpi=110); plt.close(fig)


# ------------------------------------------------------------------ 3. chord lengths
def chords(arr, axis, phase):
    a = np.moveaxis(arr, axis + 1, -1).reshape(-1, arr.shape[axis + 1]) == phase
    d = np.diff(np.pad(a.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    starts, ends = np.where(d == 1), np.where(d == -1)
    lengths = ends[1] - starts[1]
    interior = (starts[1] > 0) & (ends[1] < a.shape[1])        # drop runs cut by the cube border
    return lengths[interior]


res["chords"] = {}
fig, ax = plt.subplots(2, 3, figsize=(15, 7))
for r_, phase, lab in ((0, True, "ice (grain thickness)"), (1, False, "air (pore size)")):
    for j, (nm, axis) in enumerate(AX.items()):
        cr, cg = chords(real, axis, phase), chords(gen, axis, phase)
        ks = stats.ks_2samp(cr, cg)
        res["chords"][f"{'ice' if phase else 'air'}_{nm}"] = {"real_mean": float(cr.mean()), "gen_mean": float(cg.mean()),
                                                              "ks_stat": float(ks.statistic)}
        bins = np.arange(1, 64)
        ax[r_, j].hist(cr, bins, alpha=0.6, density=True, label=f"real (mean {cr.mean():.1f})")
        ax[r_, j].hist(cg, bins, alpha=0.6, density=True, label=f"generated (mean {cg.mean():.1f})")
        ax[r_, j].set_title(f"{lab} chords along {nm}  (KS D={ks.statistic:.3f})", fontsize=9); ax[r_, j].legend(fontsize=8)
        ax[r_, j].set_xlabel("length (voxels)")
fig.tight_layout(); fig.savefig(out / "chords.png", dpi=110); plt.close(fig)
print("\nmean chord lengths (voxels)   real / generated")
for k, v in res["chords"].items():
    print(f"  {k:8s}  {v['real_mean']:6.2f} / {v['gen_mean']:6.2f}   KS D {v['ks_stat']:.3f}")


# ------------------------------------------------------------------ 4. real-vs-fake classifier
class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        c = [1, 16, 32, 64, 64]
        self.f = nn.Sequential(*[nn.Sequential(nn.Conv3d(c[i], c[i + 1], 3, stride=2, padding=1), nn.GroupNorm(8, c[i + 1]),
                                               nn.SiLU()) for i in range(4)])
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.f(x).mean((2, 3, 4)))[:, 0]


torch.manual_seed(0)
X = torch.from_numpy(np.concatenate([real, gen])).float()[:, None]
Y = torch.cat([torch.zeros(len(real)), torch.ones(len(gen))])
perm = torch.randperm(len(X)); ntr = int(0.75 * len(X))
tr, te = perm[:ntr], perm[ntr:]
clf = Critic().cuda(); opt = torch.optim.AdamW(clf.parameters(), 1e-3, weight_decay=1e-3)
for step in range(1500):
    b = tr[torch.randint(0, len(tr), (32,))]
    xb = X[b].cuda()
    if np.random.rand() < 0.5: xb = xb.flip(3)
    if np.random.rand() < 0.5: xb = xb.flip(4)
    loss = F.binary_cross_entropy_with_logits(clf(xb), Y[b].cuda())
    opt.zero_grad(); loss.backward(); opt.step()
clf.eval()
with torch.no_grad():
    logits = torch.cat([clf(X[te[i:i + 64]].cuda()).cpu() for i in range(0, len(te), 64)])
acc = float(((logits > 0).float() == Y[te]).float().mean())
# AUC = probability that a random generated cube scores higher than a random real one (Mann-Whitney U / n1 n0)
yt, sc = Y[te].numpy(), logits.numpy()
ranks = stats.rankdata(sc)
n1, n0 = (yt == 1).sum(), (yt == 0).sum()
auc = float((ranks[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
res["classifier"] = {"test_accuracy": acc, "test_auc": auc, "n_test": int(len(te))}
print(f"\nreal-vs-fake classifier on {len(te)} unseen cubes: accuracy {acc:.3f}, AUC {auc:.3f}  (0.5 = indistinguishable)")


# ------------------------------------------------------------------ 5. memorisation
def max_iou_all(queries, chunk=2048):
    q = torch.from_numpy(queries.reshape(len(queries), -1)).cuda().float()
    qn = q.sum(1)
    best = torch.zeros(len(q), device="cuda")
    for s in range(0, len(train.cubes), chunk):
        t = torch.stack([train[i][0] for i in range(s, min(s + chunk, len(train.cubes)))]).cuda().flatten(1)
        inter = q @ t.T
        iou = inter / (qn[:, None] + t.sum(1)[None] - inter).clamp(min=1)
        best = torch.maximum(best, iou.max(1).values)
    return best.cpu().numpy()


def max_iou_shifted(queries, n_train=1000):
    idx = rng.choice(len(train.cubes), n_train, replace=False)
    t = torch.stack([train[int(i)][0] for i in idx]).cuda()          # Cubes returns (1,N,N,N)
    Ft, tn = torch.fft.rfftn(t, dim=(1, 2, 3)), t.flatten(1).sum(1)
    best = []
    for v in queries:
        q = torch.from_numpy(v).cuda().float()
        Fq = torch.fft.rfftn(q)
        inter = torch.fft.irfftn(Ft * Fq.conj()[None], s=q.shape, dim=(1, 2, 3)).flatten(1).max(1).values
        best.append(float((inter / (q.sum() + tn - inter).clamp(min=1)).max()))
    return np.array(best)


torch.backends.cuda.matmul.allow_tf32 = False
m = {"gen_all": max_iou_all(gen), "real_all": max_iou_all(real),
     "gen_shift": max_iou_shifted(gen[:200]), "real_shift": max_iou_shifted(real[:200])}
res["memorisation"] = {k: {"mean": float(v.mean()), "max": float(v.max())} for k, v in m.items()}
print(f"\nmemorisation: best IoU with training cubes (generated vs real unseen; a copy would be ~1)")
print(f"  all {len(train.cubes)} training cubes, no shift: gen {m['gen_all'].mean():.3f} (max {m['gen_all'].max():.3f})"
      f"   real {m['real_all'].mean():.3f} (max {m['real_all'].max():.3f})")
print(f"  1000 training cubes, any 3D shift:   gen {m['gen_shift'].mean():.3f} (max {m['gen_shift'].max():.3f})"
      f"   real {m['real_shift'].mean():.3f} (max {m['real_shift'].max():.3f})")

json.dump(res, open(out / "validation.json", "w"), indent=1)
print(f"\nsaved to {out}")
