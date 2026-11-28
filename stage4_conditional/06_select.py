"""Stage 4, step 6: pick the best (model, guidance) from all scored candidates; exit 0 if it beats the baseline.

A candidate counts as BETTER than the baseline C0 only if ALL hold (validation data only):
  1. composite score higher by at least 0.005
  2. at least as many physics-consistency checks pass
  3. at 96 h, iou_gain at least as good   (the long-horizon weakness we are trying to fix)
Among candidates, the best = most consistency passes, then highest composite.
The best U-Net is chosen by its lowest validation BCE (its own training metric, no sampling needed).

Writes outputs/stage4/improve/best.json:  {"diffusion_run", "guidance", "unet_run", "improved", "table": [...]}

    python stage4_conditional/06_select.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IMP = ROOT / "outputs/stage4/improve"

scores = {p.parent.name: json.load(open(p)) for p in sorted(IMP.glob("*/score.json"))}
if "C0" not in scores:
    sys.exit("baseline C0 has not been scored")
rows = []
for cand, sc in scores.items():
    for w, R in sc["by_guidance"].items():
        rows.append({"candidate": cand, "run": sc["run"], "guidance": float(w), "composite": R["composite"],
                     "iou_gain": R["iou_gain"], "iou_gain_96h": R["by_dt"]["96h"]["iou_gain"], "ssa_err": R["ssa_err"],
                     "ice_frac_err": R["ice_frac_err"], "change_recall": R["change_recall"],
                     "consistency": R["consistency_pass"]})
T = pd.DataFrame(rows)
base = T[T.candidate == "C0"].iloc[0]
T["better_than_C0"] = ((T.composite >= base.composite + 0.005) & (T.consistency >= base.consistency)
                       & (T.iou_gain_96h >= base.iou_gain_96h) & (T.candidate != "C0"))
T = T.sort_values(["better_than_C0", "consistency", "composite"], ascending=False)
print(T.round(4).to_string(index=False))

best = T.iloc[0] if T.better_than_C0.any() else base


def min_val(run_dir):
    f = Path(run_dir) / "train_log.csv"
    return float(pd.read_csv(f).val_loss_ema.min()) if f.exists() else float("inf")


unets = {d: min_val(d) for d in [ROOT / "outputs/stage4/unet_holdout-8", ROOT / "outputs/stage4/unet_v2"] if d.exists()}
unet_best = min(unets, key=unets.get)
out = {"diffusion_run": best.run, "candidate": best.candidate, "guidance": float(best.guidance),
       "improved": bool(T.better_than_C0.any()), "unet_run": str(unet_best),
       "unet_val_bce": {str(k): v for k, v in unets.items()}, "table": T.to_dict("records")}
json.dump(out, open(IMP / "best.json", "w"), indent=1)
print(f"\nbest diffusion: {best.candidate} (guidance {best.guidance}) -> improved over C0: {out['improved']}")
print(f"best U-Net: {unet_best} (val BCE {unets[unet_best]:.4f})")
sys.exit(0 if out["improved"] else 1)
