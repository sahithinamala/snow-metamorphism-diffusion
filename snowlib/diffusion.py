"""DDPM: Denoising Diffusion Probabilistic Models (Ho et al. 2020), written out plainly.

THE IDEA
  Forward process (fixed, no learning): take a real snow cube x0 and add a little Gaussian noise, T times.
  After T = 1000 steps nothing of the snow is left, only pure noise.
  Reverse process (learned): a network learns to undo ONE small noise step. Start from pure noise and apply
  it 1000 times, and a brand-new snow cube appears.

DATA SCALING
  Snow voxels are 0/1. Diffusion works on continuous numbers, so we map air -> -1 and ice -> +1. Generated
  cubes come back as continuous values, and we call 'ice' anything > 0.

THE THREE FORMULAS YOU NEED (with alpha_bar[t] = product of (1 - beta) up to step t, going from 1 down to ~0)
  1. Jump straight to any noise level t (forward):
         x_t = sqrt(alpha_bar[t]) * x0  +  sqrt(1 - alpha_bar[t]) * eps,     eps ~ N(0, 1)
     alpha_bar near 1 -> mostly snow;  alpha_bar near 0 -> mostly noise.
  2. Training loss: give the network x_t and t, ask it to guess eps:
         loss = mean( (eps - model(x_t, t))^2 )
  3. One reverse step (from x_t to the slightly cleaner x_{t-1}):
         x_{t-1} = 1/sqrt(alpha[t]) * ( x_t - beta[t]/sqrt(1 - alpha_bar[t]) * model(x_t, t) )  +  sigma[t] * z
     i.e. subtract the predicted noise (scaled), then add back a little fresh noise z (except at the last step).
"""
import math

import torch


def to_signed(x01: torch.Tensor) -> torch.Tensor:
    """0/1 -> -1/+1."""
    return x01 * 2 - 1


def cosine_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    """Noise amounts beta[t] for t = 0..T-1 (Nichol & Dhariwal 2021). Compared with the original linear
    schedule, it destroys the structure more gradually, which works better for small images/volumes."""
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(max=0.999).float()


def linear_schedule(T: int) -> torch.Tensor:
    """The original DDPM schedule, kept for comparison."""
    return torch.linspace(1e-4, 0.02, T)


class Diffusion:
    """pred = what the network outputs:
      'eps'  the noise (original DDPM). Recovering the clean cube from it divides by sqrt(alpha_bar), which
             near t = T is ~1e-4.5 -> errors blow up ~20000x. Stage 3 run 1 used this and generated 2.4x too
             much ice (clamped sampling) or exploded (unclamped).
      'v'    v = sqrt(ab)*eps - sqrt(1-ab)*x0 (Salimans & Ho 2022). Both the clean cube and the noise follow
             from v and x_t without dividing by anything small, so it is stable at every noise level."""

    def __init__(self, T: int = 1000, schedule: str = "cosine", device="cuda", pred: str = "eps"):
        self.T, self.pred = T, pred
        self.betas = (cosine_schedule(T) if schedule == "cosine" else linear_schedule(T)).to(device)
        self.alphas = 1 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, 0)
        self.alpha_bar_prev = torch.cat([torch.ones(1, device=device), self.alpha_bar[:-1]])
        # variance of the fresh noise added in each reverse step ("posterior variance")
        self.sigma = torch.sqrt(self.betas * (1 - self.alpha_bar_prev) / (1 - self.alpha_bar))

    @staticmethod
    def _bc(v, t):
        """Pick v[t] per sample and reshape to (B, 1, 1, 1, 1) so it broadcasts over the cube."""
        return v[t].view(-1, 1, 1, 1, 1)

    # ---- 1. forward process ---------------------------------------------------------------------
    def q_sample(self, x0, t, eps=None):
        if eps is None:
            eps = torch.randn_like(x0)
        ab = self._bc(self.alpha_bar, t)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps, eps

    # ---- 2. training loss -------------------------------------------------------------------------
    def target(self, x0, eps, t):
        """What the network is trained to output."""
        if self.pred == "eps":
            return eps
        ab = self._bc(self.alpha_bar, t)
        return ab.sqrt() * eps - (1 - ab).sqrt() * x0

    def loss(self, model, x0, **cond):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)   # a random noise level per sample
        xt, eps = self.q_sample(x0, t)
        out = model(xt, t, **cond)
        return torch.mean((self.target(x0, eps, t) - out.float()) ** 2)

    def to_x0_eps(self, xt, t, out):
        """Turn the network output into (guess of the clean cube, guess of the noise)."""
        ab = self._bc(self.alpha_bar, t)
        if self.pred == "eps":
            return (xt - (1 - ab).sqrt() * out) / ab.sqrt(), out
        x0 = ab.sqrt() * xt - (1 - ab).sqrt() * out
        eps = (1 - ab).sqrt() * xt + ab.sqrt() * out
        return x0, eps

    def predict_x0(self, xt, t, eps_pred):
        """Rearranged formula 1: the clean cube implied by a noise guess. Useful to watch sampling."""
        ab = self._bc(self.alpha_bar, t)
        return (xt - (1 - ab).sqrt() * eps_pred) / ab.sqrt()

    # ---- 3b. fast sampling (DDIM, Song et al. 2021) -----------------------------------------------
    @torch.no_grad()
    def sample_fast(self, model, shape, steps: int = 100, eta: float = 1.0, **cond):
        """Same trained model, but visit only `steps` evenly spaced noise levels instead of all T.
        At each visited level: guess the clean cube x0 and the noise eps, then jump straight to the next level:
            x_prev = sqrt(ab_prev)*x0 + sqrt(1 - ab_prev - s²)*eps + s*z
        eta = 1: adds fresh noise like DDPM (diverse samples); eta = 0: deterministic given the start noise.
        CAUTION (measured on the Stage 3 v-model): fewer steps -> systematically LESS ice (20 steps: 0.003,
        100: 0.051, 250: 0.078, vs 0.091 for the full DDPM; real snow 0.108). The layout is decided in the
        first, noisiest steps and big evenly spaced jumps rush through them. Use the full sampler for results."""
        x = torch.randn(shape, device=self.betas.device)
        ts = torch.linspace(self.T - 1, 0, steps, device=x.device).round().long()
        for i, t in enumerate(ts):
            tt = t.repeat(shape[0])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, tt, **cond).float()
            x0, eps = self.to_x0_eps(x, tt, out)
            x0 = x0.clamp(-1, 1)
            ab = self.alpha_bar[t]
            if i == len(ts) - 1:
                return x0
            ab_prev = self.alpha_bar[ts[i + 1]]
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()          # re-derive eps after clamping
            s = eta * torch.sqrt((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev))
            x = ab_prev.sqrt() * x0 + (1 - ab_prev - s ** 2).clamp(min=0).sqrt() * eps + s * torch.randn_like(x)

    # ---- 3. reverse process (sampling) ------------------------------------------------------------
    @torch.no_grad()
    def sample(self, model, shape, snapshots=(), clip=True, **cond):
        """Generate cubes from pure noise. Returns the final cubes and {t: predicted clean cube} at the
        requested snapshot steps, so you can watch structure emerge."""
        x = torch.randn(shape, device=self.betas.device)
        saved = {}
        for t in reversed(range(self.T)):
            tt = torch.full((shape[0],), t, device=x.device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, tt, **cond).float()
            x0, eps = self.to_x0_eps(x, tt, out)
            if clip:
                # stabiliser: clamp the clean-cube guess to the valid range [-1, 1], re-derive eps from it
                x0 = x0.clamp(-1, 1)
                ab = self._bc(self.alpha_bar, tt)
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            if t in snapshots:
                saved[t] = x0.clamp(-1, 1).cpu()
            # mean of x_{t-1}, written as a blend of the clean-cube guess and x_t ("posterior mean").
            # Same maths as formula 3 above, but with no division by the tiny sqrt(alpha[t]) near t = T.
            ab, abp = self._bc(self.alpha_bar, tt), self._bc(self.alpha_bar_prev, tt)
            beta, alpha = self._bc(self.betas, tt), self._bc(self.alphas, tt)
            mean = abp.sqrt() * beta / (1 - ab) * x0 + alpha.sqrt() * (1 - abp) / (1 - ab) * x
            x = mean + (self._bc(self.sigma, tt) * torch.randn_like(x) if t > 0 else 0)
        return x, saved
