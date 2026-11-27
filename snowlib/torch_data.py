"""PyTorch Dataset over the cube pairs made by stage2_baseline/02_make_patches.py."""
import numpy as np
import torch
from torch.utils.data import Dataset


def load_pairs(path, split: str):
    d = np.load(path)
    return d[f"{split}_x"], d[f"{split}_y"], d[f"{split}_meta"], int(d["n"])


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
