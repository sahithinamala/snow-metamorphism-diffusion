"""Stage 4+: everything about CONDITIONAL models in one place, so training, scoring, demo and Stage 5 agree.

Condition versions (stored in each checkpoint's args as cond_v; old checkpoints = 1):
  v1  [-T/20, G/100, Δt/96]                                       3 numbers, as stored in the pair files
  v2  [-T/20, Arrhenius(T), G/100, Δt/96, log Δt, present-flag]   6 numbers
      Arrhenius(T) = exp(-6849 (1/T - 1/270.15)): the coarsening-rate factor fitted in Stage 5 physics
      calibration (1 at -3 °C, ~0.31 at -17 °C). Giving the network physically meaningful features makes
      interactions (e.g. cold AND strong gradient) easier to get right.
      log Δt: 4 h -> 0, 96 h -> 1 (change is roughly logarithmic in time).
      present-flag = 1 normally, 0 when the condition is DROPPED (classifier-free guidance training).

Classifier-free guidance (CFG, Ho & Salimans 2022): during training the snow-now channel AND the conditions are
hidden (zeroed) for a fraction of samples, so one network learns both p(future | snow, conditions) and
p(future). At sampling, v = v_uncond + w·(v_cond - v_uncond): w = 1 is plain conditional sampling, w > 1 pushes
harder towards 'this snow under these conditions' -- the fix for samples that drift away from their input.
"""
import math

import torch

from .diffusion import Diffusion, to_signed
from .models import DenoiserUNet3D

COND_DIM = {1: 3, 2: 6}


def cond_features(c3: torch.Tensor, version: int) -> torch.Tensor:
    """c3: (B, 3) = [-T/20, G/100, Δt/96] as stored in the pair files."""
    if version == 1:
        return c3
    t_k = -20.0 * c3[:, 0] + 273.15
    arrhenius = torch.exp(-6849.0 * (1.0 / t_k - 1.0 / 270.15))
    dt_h = (96.0 * c3[:, 2]).clamp(min=1.0)
    logdt = torch.log(dt_h / 4.0) / math.log(24.0)
    return torch.stack([c3[:, 0], arrhenius, c3[:, 1], c3[:, 2], logdt, torch.ones_like(arrhenius)], dim=1)


def build_model(args: dict) -> DenoiserUNet3D:
    """Rebuild the network described by a checkpoint's args (works for old and new checkpoints)."""
    ch = tuple(int(c) for c in args["ch"].split(","))
    return DenoiserUNet3D(in_ch=2 if args["kind"] == "diffusion" else 1, cond_dim=COND_DIM[args.get("cond_v", 1)],
                          ch=ch, film=args.get("film", False))


def load(ckpt_path, weights="ema"):
    ck = torch.load(ckpt_path, map_location="cuda")
    m = build_model(ck["args"]).cuda().eval()
    m.load_state_dict(ck[weights])
    return m, ck["args"], ck["step"]


class CondDiffusion:
    """Sample futures: sampler.sample(x_now01 (B,1,N,N,N), c3 (B,3), n) -> bool (n*B, N,N,N), ensemble-major."""

    def __init__(self, ckpt_path, guidance: float = 1.0):
        self.model, self.args, self.step = load(ckpt_path)
        self.v = self.args.get("cond_v", 1)
        self.w = guidance
        if guidance != 1.0 and not self.args.get("cfg_drop", 0):
            raise ValueError("guidance != 1 needs a model trained with --cfg_drop > 0")
        self.diff = Diffusion(T=1000, schedule="cosine", pred="v")

    @torch.no_grad()
    def sample(self, x01, c3, n: int = 1, steps: int = 0):
        xs = to_signed(x01.cuda()).repeat(n, 1, 1, 1, 1)
        c = cond_features(c3.cuda().float(), self.v).repeat(n, 1)
        if self.w == 1.0:
            den = lambda xt, t: self.model(torch.cat([xt, xs], 1), t, c)
        else:
            x_null, c_null = torch.zeros_like(xs), torch.zeros_like(c)

            def den(xt, t):          # conditional and unconditional in ONE batched forward pass
                out = self.model(torch.cat([torch.cat([xt, xs], 1), torch.cat([xt, x_null], 1)]),
                                 torch.cat([t, t]), torch.cat([c, c_null])).float()
                oc, ou = out.chunk(2)
                return ou + self.w * (oc - ou)
        out = self.diff.sample_fast(den, xs.shape, steps=steps) if steps else self.diff.sample(den, xs.shape)[0]
        return (out > 0)[:, 0]


class CondUNet:
    """Deterministic baseline: predictor.prob(x_now01, c3) -> ice probability (B, N,N,N)."""

    def __init__(self, ckpt_path):
        self.model, self.args, self.step = load(ckpt_path)
        self.v = self.args.get("cond_v", 1)

    @torch.no_grad()
    def prob(self, x01, c3):
        c = cond_features(c3.cuda().float(), self.v)
        t0 = torch.zeros(len(x01), dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.sigmoid(self.model(x01.cuda(), t0, c).float())[:, 0]
