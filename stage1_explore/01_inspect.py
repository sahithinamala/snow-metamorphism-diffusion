"""Step 1: open a 3D time series and look at what is inside, without loading it all.

    python stage1_explore/01_inspect.py DF_light_grad_10_3
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snowlib.dataset import (Experiment, VOXEL_UM, available_experiments, open_experiment, scan_hours)

name = sys.argv[1] if len(sys.argv) > 1 else available_experiments()[0]
a = open_experiment(name)   # lazy: only metadata is read here
exp = Experiment.from_name(name)
T, Z, Y, X = a.shape

print(exp.describe())
print(f"array shape (T, Z, Y, X) = {a.shape}, dtype = {a.dtype}")
print(f"  {T} scans: {scan_hours(0)} h ... {scan_hours(T - 1)} h")
print(f"  physical size: Z {Z * VOXEL_UM / 1000:.2f} mm, Y {Y * VOXEL_UM / 1000:.2f} mm, X {X * VOXEL_UM / 1000:.2f} mm")
print(f"  one scan in memory: {Z * Y * X / 1e9:.2f} GB; whole series: {a.nbytes / 1e9:.1f} GB")
print(f"  stored as {a.nchunks} compressed chunks of {a.chunks}, ~{a.nbytes_stored / 1e9:.1f} GB on disk")

s = a[0, Z // 2]            # one horizontal slice = 1300 x 1300 values
vals, counts = np.unique(s, return_counts=True)
print(f"values in a slice: {dict(zip(vals.tolist(), counts.tolist()))}  (0 = air, 1 = ice)")
