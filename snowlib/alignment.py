"""Undo the settling, so 'the same place' at two times means 'the same snow'.

The snow column compacts downward: between two scans, a layer at height z moves down by d_t(z) voxels,
with d ≈ 0 at the bottom (z=0) and ~4-5 voxels per 4 h near the top (found in Stage 1).

Method:
  1. For each consecutive pair of scans (t, t+1), cut horizontal slabs at several heights and measure how
     far each slab moved in z with phase cross-correlation (finds the shift that best overlays two images).
  2. Interpolate between slab heights -> d_t(z) for every z.
  3. To follow a piece of snow that sits at height z at time t:  z(t+1) = z(t) - d_t(z(t)),  repeat.
x/y shifts are < 0.5 voxel, so we ignore them.
"""
import numpy as np
from skimage.registration import phase_cross_correlation

SLAB = 128           # thickness of each measured slab (voxels)
XY = 384             # size of the horizontal window used for matching


def measure_z_shifts(a, n_slabs: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Returns (z_centres [n_slabs], shifts [T-1, n_slabs]); shifts[t, i] = how far (voxels) the snow at
    height z_centres[i] moved DOWN between scan t and scan t+1."""
    T, Z, Y, X = a.shape
    starts = np.linspace(8, Z - 8 - SLAB, n_slabs).astype(int)
    ys = slice(Y // 2 - XY // 2, Y // 2 + XY // 2)
    xs = slice(X // 2 - XY // 2, X // 2 + XY // 2)
    zmin, zmax = starts[0], starts[-1] + SLAB
    shifts = np.zeros((T - 1, n_slabs))
    prev = a[0, zmin:zmax, ys, xs].astype(np.float32)
    for t in range(T - 1):
        cur = a[t + 1, zmin:zmax, ys, xs].astype(np.float32)
        for i, z0 in enumerate(starts - zmin):
            s, _, _ = phase_cross_correlation(prev[z0:z0 + SLAB], cur[z0:z0 + SLAB], upsample_factor=4)
            # s[0] > 0 means the content of `cur` sits s[0] voxels LOWER than in `prev`
            shifts[t, i] = s[0]
        prev = cur
    return starts + SLAB / 2, shifts


def track_z(z_start: float, t_start: int, k: int, z_centres: np.ndarray, shifts: np.ndarray) -> float:
    """Where is the snow that was at height z_start at scan t_start, k scans later?"""
    z = float(z_start)
    for t in range(t_start, t_start + k):
        z -= np.interp(z, z_centres, shifts[t])
    return z
