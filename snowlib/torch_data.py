"""PyTorch Dataset over the cube pairs made by stage2_baseline/02_make_patches.py."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_pairs(path, split: str):
    d = np.load(path)
    return d[f"{split}_x"], d[f"{split}_y"], d[f"{split}_meta"], int(d["n"])


class CondPairs(Dataset):
    """Stage 4+: (now, future, conditions) from the per-experiment shards made by stage4_conditional/02_make_pairs.py.

    shards: list of .npz paths. split: 'train' / 'val' (position split inside each experiment) or 'all'.
    Returns x (1,N,N,N) and y (1,N,N,N) as 0/1 floats, and cond (3,) = [temperature, gradient, Δt] scaled."""

    def __init__(self, shards, split: str = "train", augment: bool = False, ctx_dir=None, physics_coef=None):
        """ctx_dir: folder with <exp>.npz context files from stage4_conditional/07_add_context.py. When given,
        items are (x, y, cond, ctx) with ctx = (1,N,N,N) ice counts 0..8 of the 2x-downsampled 128³ neighbourhood.
        physics_coef: Arrhenius coefficients (snowlib/physics.py). When given, the PHYSICS PREDICTION of the
        (augmented) snow-now cube is appended as the last item, (1,N,N,N) 0/1. Computed here, in the loader
        workers (~25 ms per cube on CPU), so training doesn't wait for it."""
        self.physics_coef = physics_coef
        xs, ys, conds, metas, names, ctxs = [], [], [], [], [], []
        for s in shards:
            d = np.load(s)
            m = d["split"] == split if split != "all" else np.ones(len(d["split"]), bool)
            xs.append(d["x"][m]); ys.append(d["y"][m]); conds.append(d["cond"][m]); metas.append(d["meta"][m])
            names += [str(d["name"])] * int(m.sum())
            self.n = int(d["n"])
            if ctx_dir is not None:
                ctxs.append(np.load(Path(ctx_dir) / Path(s).name)["ctx"][m])
        self.ctx = np.concatenate(ctxs) if ctx_dir is not None else None
        self.x, self.y = np.concatenate(xs), np.concatenate(ys)
        self.cond, self.meta = np.concatenate(conds), np.concatenate(metas)   # meta: (t, k, z0, y0, x0, zt)
        self.names = np.array(names)
        self.augment = augment

    def __len__(self):
        return len(self.x)

    def _unpack(self, packed):
        return np.unpackbits(packed)[: self.n ** 3].reshape(self.n, self.n, self.n)

    def __getitem__(self, i):
        arrs = [self._unpack(self.x[i]), self._unpack(self.y[i])]
        if self.ctx is not None:
            arrs.append(self.ctx[i])                       # centred on the cube, so it flips the same way
        if self.augment:                                   # y/x only -- never flip z (gravity, gradient)
            if np.random.rand() < 0.5:
                arrs = [a[:, ::-1] for a in arrs]
            if np.random.rand() < 0.5:
                arrs = [a[:, :, ::-1] for a in arrs]
            if np.random.rand() < 0.5:
                arrs = [a.transpose(0, 2, 1) for a in arrs]
        to_t = lambda v: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))[None]
        out = (to_t(arrs[0]), to_t(arrs[1]), torch.from_numpy(self.cond[i]))
        if self.ctx is not None:
            out = out + (to_t(arrs[2]),)
        if self.physics_coef is not None:                  # coarsening is isotropic, so flips/transposes commute
            from .physics import physics_cube
            out = out + (to_t(physics_cube(arrs[0] > 0, self.cond[i], self.physics_coef)),)
        return out


class Cubes(Dataset):
    """Single real cubes (no pairs) for Stage 3: both the 'input' and 'target' cubes of every pair are just
    examples of real snow. Returns float (1, N, N, N), 1 = ice. Same y/x-only augmentation as CubePairs."""

    def __init__(self, path, split: str, augment: bool = False):
        x, y, _, self.n = load_pairs(path, split)
        self.cubes = np.concatenate([x, y])
        self.augment = augment

    def __len__(self):
        return len(self.cubes)

    def __getitem__(self, i):
        v = np.unpackbits(self.cubes[i])[: self.n ** 3].reshape(self.n, self.n, self.n)
        if self.augment:
            if np.random.rand() < 0.5:
                v = v[:, ::-1]
            if np.random.rand() < 0.5:
                v = v[:, :, ::-1]
            if np.random.rand() < 0.5:
                v = v.transpose(0, 2, 1)
        return torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))[None]


class CubePairs(Dataset):
    """Returns (input, target), each a float tensor of shape (1, N, N, N) with 1 = ice, 0 = air.

    Augmentation (train only): random flips of y and x, and swapping y<->x. These create 'new' samples
    that are physically just as valid. We never flip z: gravity and the temperature gradient point
    along z, so up and down are NOT interchangeable."""

    def __init__(self, path, split: str, augment: bool = False):
        self.x, self.y, self.meta, self.n = load_pairs(path, split)
        self.augment = augment

    def __len__(self):
        return len(self.x)

    def _unpack(self, packed):
        return np.unpackbits(packed)[: self.n ** 3].reshape(self.n, self.n, self.n)

    def __getitem__(self, i):
        x, y = self._unpack(self.x[i]), self._unpack(self.y[i])     # axes (z, y, x)
        if self.augment:
            if np.random.rand() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
            if np.random.rand() < 0.5:
                x, y = x.transpose(0, 2, 1), y.transpose(0, 2, 1)
        to_t = lambda v: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))[None]
        return to_t(x), to_t(y)
