"""Everything needed to find and open the snow experiments.

Dataset: Dick et al. 2026, PANGAEA https://doi.org/10.1594/PANGAEA.992556
Paper:   https://doi.org/10.5194/essd-2026-36

Each experiment is one zarr array of shape (T, Z, Y, X), dtype uint8:
    0 = air, 1 = ice
    T  = scan index; scan t was taken at t * 4 hours
    voxel size = 8.5 micrometres in every direction
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr

DATA_DIR = Path("/home/ubuntu/us-west-3-fs/sahithi/_exp/data")
# Not stored in the zarr files (their attributes are empty) -- taken from the PANGAEA dataset abstract:
#   "scanning was performed every 4 hours at a spatial resolution of 8.5 µm"
# Cross-check: 42 scans -> 41 intervals x 4 h = 164 h ≈ the stated 7-day experiment length.
VOXEL_UM = 8.5            # micrometres per voxel edge
HOURS_PER_SCAN = 4
# Physical constant, not from the dataset: density of pure ice near 0 °C (≈918 at -17 °C, negligible).
ICE_DENSITY = 917.0       # kg/m^3, used to turn ice fraction into snow density

SNOW_TYPES = {
    "DF": "decomposing / fragmented precipitation particles",
    "RG": "rounded grains",
    "FC": "faceted crystals",
    "DH": "depth hoar",
}


@dataclass
class Experiment:
    """The environmental conditions, decoded from a name like 'RG_light_grad_40_8'."""
    name: str
    snow_type: str        # DF / RG / FC / DH
    density: str          # light / dense
    gradient_K_per_m: int # 0 for 'iso'
    mean_temp_C: int      # negative, e.g. -3

    @classmethod
    def from_name(cls, name: str) -> "Experiment":
        name = name.replace("_seg", "").replace(".zarr", "")
        parts = name.split("_")
        snow, dens = parts[0], parts[1]
        if parts[2] == "iso":
            grad, temp = 0, int(parts[3])
        else:  # 'grad'
            grad, temp = int(parts[3]), int(parts[4])
        return cls(name, snow, dens, grad, -temp)

    def cond_vector(self, dt_hours: float) -> np.ndarray:
        """The environmental conditions as numbers the network can use (Stage 4+), each scaled to roughly 0..1
        so no single input dominates:
            [mean temperature, temperature gradient, prediction time]
        Snow type and density are NOT given: the network sees them directly in the initial structure."""
        return np.array([-self.mean_temp_C / 20.0,           # -3 °C -> 0.15, -17 °C -> 0.85
                         self.gradient_K_per_m / 100.0,       # 0 .. 1
                         dt_hours / 96.0],                    # 4 h -> 0.04, 96 h -> 1
                        dtype=np.float32)

    def describe(self) -> str:
        return (f"{self.name}: {SNOW_TYPES[self.snow_type]}, {self.density} snow, "
                f"gradient {self.gradient_K_per_m} K/m, mean temperature {self.mean_temp_C} °C")


def zarr_path(name: str) -> Path:
    name = name.replace("_seg", "")
    return DATA_DIR / f"{name}_seg" / f"{name}_seg.zarr" / "array"


def available_experiments() -> list[str]:
    """Names of experiments that have been downloaded and unzipped."""
    return sorted(p.name.replace("_seg", "") for p in DATA_DIR.glob("*_seg")
                  if zarr_path(p.name).exists())


def open_experiment(name: str) -> zarr.Array:
    """Open lazily: nothing is read from disk until you slice it.
    a[t] reads one full scan (~1.5 GB); a[t, z] reads one horizontal slice."""
    return zarr.open(str(zarr_path(name)), mode="r")


def scan_hours(t: int) -> int:
    return t * HOURS_PER_SCAN


def center_crop(n: int, shape: tuple) -> tuple:
    """Slices for an n x n x n cube in the middle of a (Z, Y, X) volume."""
    return tuple(slice((s - min(n, s)) // 2, (s - min(n, s)) // 2 + min(n, s)) for s in shape)


def load_scan(a: zarr.Array, t: int, crop: int | None = None) -> np.ndarray:
    """One 3D scan as a bool array (True = ice), optionally centre-cropped."""
    if crop is None:
        return a[t].astype(bool)
    zs, ys, xs = center_crop(crop, a.shape[1:])
    return a[t, zs, ys, xs].astype(bool)
