#!/usr/bin/env bash
# PHYSICS-GUIDED diffusion (README §10.10, §11.10): the C3 recipe + one extra input channel = the physics prediction
# (curvature-driven coarsening, calibrated on the training experiments only). The network learns the CORRECTION
# to physics. Everything else is identical to C3, so any difference is the physics channel.
#   1. train  (30k steps, holdout -8)                         -> outputs/stage4/diffusion_v2_phys
#   2. score on validation at w = 1 and 2, select vs C3:2.0   -> outputs/stage4/improve4/   (model choice: val only)
#   3. Stage 5 on the held-out -8 °C cubes (same 560 cubes as §11.6, w = 2 fixed in advance) -> outputs/stage5_phys
#     bash run_physics.sh          progress: tail -f outputs/pipeline/phys.log
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=outputs/pipeline; mkdir -p "$LOG"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/phys.log"; }
run() { local name=$1; shift; say "START $name"; "$@" > "$LOG/phys_$name.log" 2>&1; local rc=$?; say "END   $name (exit $rc)"; return $rc; }
RUN=outputs/stage4/diffusion_v2_phys
IMP=outputs/stage4/improve4

say "=== physics-guided run started ==="
[ -f $RUN/best.pt ] && [ -f $RUN/train_log.csv ] || run train $PY stage4_conditional/02_train.py --kind diffusion --film \
    --cond_v 2 --cfg_drop 0.15 --oversample_long --holdout -8 --steps 30000 \
    --physics_cal outputs/stage5/physics_calibration.json --run_name diffusion_v2_phys || exit 1
mkdir -p $IMP/C3; cp outputs/stage4/improve/C3/score.json $IMP/C3/
[ -f $IMP/P/score.json ] || run score $PY stage4_conditional/05_score.py --run $RUN --guidance 1 2 --out $IMP/P
run select $PY stage4_conditional/06_select.py --dir $IMP --baseline C3:2.0     # exit 1 = not better than C3
run stage5 $PY stage5_research/02_evaluate.py --holdout -8 --diffusion_run $RUN --unet_run outputs/stage4/unet_v2 \
    --guidance 2 --n_ens 1 --per_k_heldout 8 --out outputs/stage5_phys
say "=== PHYSICS-GUIDED DONE ==="; touch "$LOG/PHYS_DONE"
