"""A simple PHYSICS-BASED predictor: curvature-driven coarsening.

Physics: ice sublimates where the surface is sharply curved (tips, thin branches: higher vapour pressure) and
re-deposits on flatter or concave parts. Net effect: interfaces smooth out at fixed ice mass, grains round and
coarsen. The simplest numerical model of 'interface moves to reduce curvature, volume conserved' is:
    blur the ice indicator with a Gaussian of width sigma, then threshold it so the ice FRACTION stays the same.
Blurring for a time Δt with diffusion coefficient D gives sigma² = 2·D·Δt, so
    sigma(Δt) = sqrt(2 · D · Δt)
and D (voxels²/hour) is a rate that depends on the conditions. Temperature enters through an Arrhenius law
(vapour pressure grows ~exponentially with temperature), plus the gradient and the starting snow's detail s0:
    ln D = a - b / T_kelvin + c · gradient + d · ln(s0) + e · fresh
(fresh = 1 for fresh DF snow, which coarsens differently). Fitted on the TRAINING experiments only.

What it ignores (honestly): the temperature GRADIENT's real effect (vapour flux along z -> faceting, depth hoar,
upward ice transport), settling, grain-boundary effects. It is a baseline, not a full snow model; a proper
simulation would solve vapour diffusion in the pore space (e.g. the models used by the dataset authors).
"""
import numpy as np
from scipy import ndimage


def coarsen(x: np.ndarray, sigma: float) -> np.ndarray:
    """Blur + volume-preserving threshold. x: bool cube. Returns bool cube with the same ice fraction."""
    if sigma <= 0 or x.sum() == 0:
        return x.copy()
    b = ndimage.gaussian_filter(x.astype(np.float32), sigma, mode="nearest")
    thr = np.quantile(b, 1 - x.mean())
    return b > thr


def sigma_for(D: float, dt_hours: float) -> float:
    return float(np.sqrt(2 * D * dt_hours))


class ArrheniusRate:
    """ln D = a - b / T_K + c * grad  [+ d * ln(s0)]
    s0 = surface per ice voxel of the STARTING snow: fine, detailed snow (high s0) coarsens faster than snow that
    is already rounded. The learned models see the starting structure, so the physics baseline should too."""

    def fit(self, temps_C, grads, Ds, s0=None, fresh=None):
        """fresh: 1 for fresh DF snow, 0 otherwise (optional extra term e * fresh)."""
        cols = [np.ones(len(Ds)), -1.0 / (np.asarray(temps_C) + 273.15), np.asarray(grads, float)]
        if s0 is not None:
            cols.append(np.log(np.asarray(s0)))
        if fresh is not None:
            cols.append(np.asarray(fresh, float))
        self.has_s0, self.has_fresh = s0 is not None, fresh is not None
        self.coef, *_ = np.linalg.lstsq(np.c_[tuple(cols)], np.log(Ds), rcond=None)
        return self

    def __call__(self, temp_C, grad, s0=None, fresh=None):
        a, b, c = self.coef[:3]
        lnD = a - b / (temp_C + 273.15) + c * grad
        i = 3
        if getattr(self, "has_s0", len(self.coef) >= 4):
            lnD += self.coef[i] * np.log(np.clip(s0, 0.05, 2.0)); i += 1
        if getattr(self, "has_fresh", False):
            lnD += self.coef[i] * float(fresh)
        return float(np.exp(lnD))


def physics_cube(x: np.ndarray, c3, coef) -> np.ndarray:
    """The physics prediction for ONE cube, from the same inputs the learned models get.
    x: bool (N,N,N) snow now. c3: [-T/20, G/100, Δt/96] (the pair-file condition vector).
    coef: ArrheniusRate coefficients [a, b, c, d] with the ln s0 term, fitted on TRAINING experiments only.
    Used as an extra input channel by the physics-guided diffusion model (Stage 4, --physics_cal): the network
    then only has to learn the CORRECTION to physics (what curvature-driven coarsening misses)."""
    from .metrics import surface_per_ice_voxel        # local import: metrics pulls in skimage
    temp_C, grad, dt_h = -20.0 * float(c3[0]), 100.0 * float(c3[1]), 96.0 * float(c3[2])
    s0 = surface_per_ice_voxel(x)
    if not np.isfinite(s0):                            # all-air or all-ice cube: nothing to coarsen
        return x.copy()
    law = ArrheniusRate()
    law.coef, law.has_s0, law.has_fresh = np.asarray(coef, float), True, False
    return coarsen(x, sigma_for(law(temp_C, grad, s0), dt_h))
