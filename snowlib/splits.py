"""Which experiments are HELD OUT (never seen in training or model selection).

A split is written as a short spec string:
    "-8"        every experiment at mean temperature -8 °C (the original Stage 5 split; plain numbers = temperature)
    "T:-8"      the same, written explicitly
    "grad:40"   every experiment with a 40 K/m temperature gradient
    "type:FC"   every experiment of one snow type (DF / RG / FC / DH)
    "exp:NAME"  a single experiment
Old checkpoints store the holdout as the integer -8; that still works.
"""
from .dataset import Experiment


def parse(spec):
    s = str(spec).strip()
    if ":" not in s:
        return "T", int(float(s))
    key, val = s.split(":", 1)
    key = {"t": "T", "temp": "T", "grad": "grad", "type": "type", "exp": "exp"}[key.lower()]
    return key, (val if key in ("type", "exp") else int(val))


def is_heldout(name: str, spec) -> bool:
    e = Experiment.from_name(name)
    key, val = parse(spec)
    return {"T": e.mean_temp_C == val, "grad": e.gradient_K_per_m == val, "type": e.snow_type == val,
            "exp": e.name == val}[key]


def label(spec) -> str:
    """Human-readable, e.g. '-8 °C' or 'gradient 40 K/m'."""
    key, val = parse(spec)
    return {"T": f"{val} °C", "grad": f"gradient {val} K/m", "type": f"snow type {val}", "exp": str(val)}[key]


def tag(spec) -> str:
    """File-name-safe, e.g. '-8' or 'grad40'."""
    key, val = parse(spec)
    return str(val) if key == "T" else f"{key}{val}"
