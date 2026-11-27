"""Numbers that describe a snow microstructure. These are the standard quantities snow physicists use,
and later stages reuse them to judge whether a predicted structure is 'physically right'."""
import numpy as np
from scipy import ndimage
from skimage import measure

from .dataset import ICE_DENSITY, VOXEL_UM


def ice_fraction(vol: np.ndarray) -> float:
    """Share of voxels that are ice (0..1). Snow is mostly air, so this is small (~0.1)."""
    return float(vol.mean())


def snow_density(vol: np.ndarray) -> float:
    """kg/m^3. Fresh snow ~50-150, old dense snow ~300-500."""
    return ice_fraction(vol) * ICE_DENSITY


def surface_area_m2(vol: np.ndarray) -> float:
    """Area of the ice/air interface, measured on a smooth triangle mesh (marching cubes)."""
    padded = np.pad(vol.astype(np.float32), 1)  # close the surface at the crop border
    verts, faces, _, _ = measure.marching_cubes(padded, level=0.5, spacing=(VOXEL_UM * 1e-6,) * 3)
    return float(measure.mesh_surface_area(verts, faces))


def ssa(vol: np.ndarray) -> float:
    """Specific surface area, m^2 per kg of ice. THE key metamorphism number:
    thin needles = lots of surface per mass (high SSA); rounded blobs = low SSA.
    Metamorphism almost always makes SSA go down over time."""
    ice_mass = vol.sum() * (VOXEL_UM * 1e-6) ** 3 * ICE_DENSITY
    return surface_area_m2(vol) / ice_mass


def optical_diameter_um(vol: np.ndarray) -> float:
    """Diameter of ice spheres that would have the same SSA. An intuitive 'grain size' in micrometres."""
    return 6.0 / (ICE_DENSITY * ssa(vol)) * 1e6


def n_ice_pieces(vol: np.ndarray) -> int:
    """Number of separate ice pieces (6-connected). Drops as small bits evaporate or merge."""
    _, n = ndimage.label(vol)
    return int(n)


def vertical_profile(vol: np.ndarray) -> np.ndarray:
    """Ice fraction of each horizontal layer, from z=0 to z=end. Shows whether ice moves up/down."""
    return vol.mean(axis=(1, 2))


def change(prev: np.ndarray, curr: np.ndarray) -> dict:
    """What happened between two scans, as fractions of all voxels."""
    return {
        "gained": float((~prev & curr).mean()),   # air -> ice (vapour deposited)
        "lost": float((prev & ~curr).mean()),     # ice -> air (sublimated)
        "unchanged_ice": float((prev & curr).mean()),
    }


def surface_per_ice_voxel(v: np.ndarray) -> float:
    """Interface area per ice voxel inside a cube (∝ SSA; no border padding, so only real interfaces count).
    Used to compare small cubes (Stage 2+), where absolute SSA in m²/kg would be noisy."""
    if v.sum() == 0 or v.all():
        return np.nan
    verts, faces, _, _ = measure.marching_cubes(v.astype(np.float32), 0.5)
    return measure.mesh_surface_area(verts, faces) / v.sum()


def summary(vol: np.ndarray) -> dict:
    if vol.sum() == 0 or vol.all():          # empty/broken scan (a few experiments have missing scans)
        return {k: np.nan for k in ("ice_fraction", "density_kg_m3", "ssa_m2_kg", "optical_diameter_um", "n_ice_pieces")}
    return {
        "ice_fraction": ice_fraction(vol),
        "density_kg_m3": snow_density(vol),
        "ssa_m2_kg": ssa(vol),
        "optical_diameter_um": optical_diameter_um(vol),
        "n_ice_pieces": n_ice_pieces(vol),
    }
