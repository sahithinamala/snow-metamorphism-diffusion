#!/usr/bin/env bash
# PHYSICS-GUIDED diffusion trained on ALL 24 horizons (replaces run_physics.sh, which was stopped at 16k steps).
# Same as C3 (FiLM, cond v2, CFG drop 0.15, √k oversampling, 30k steps) + the physics channel, but trained on pairs
# for every horizon k = 1..24 scans (4..96 h) instead of 5. Scoring and Stage 5 still use the ORIGINAL pairs, so
# their cubes are identical to C3's.
#   0. pairs for all 24 horizons, 16 training experiments of the -8 °C split, 2 parallel streams (~64 GB RAM each)
#                                                                  -> outputs/stage4/pairs_allk/
#   1. train                                                       -> outputs/stage4/diffusion_v2_phys_allk
#   2. score on validation at w = 1 and 2, select vs C3:2.0        -> outputs/stage4/improve4/
#   3. Stage 5 on the held-out -8 °C cubes (same 560 as §11.6, w = 2 fixed in advance) -> outputs/stage5_phys_allk
#     bash run_physics_allk.sh       progress: tail -f outputs/pipeline/phys_allk.log
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=outputs/pipeline; mkdir -p "$LOG"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/phys_allk.log"; }
run() { local name=$1; shift; say "START $name"; "$@" > "$LOG/phys_allk_$name.log" 2>&1; local rc=$?; say "END   $name (exit $rc)"; return $rc; }
RUN=outputs/stage4/diffusion_v2_phys_allk
IMP=outputs/stage4/improve4
G1="DF_light_grad_10_3 DF_light_grad_100_3 DH_light_iso_3 RG_dense_grad_10_3 RG_dense_grad_100_3 RG_light_grad_10_17 RG_light_grad_40_17 RG_light_grad_100_17"
G2="DF_light_grad_40_3 DF_light_iso_3 FC_light_iso_3 RG_dense_grad_40_3 RG_light_grad_10_3 RG_light_grad_40_3 RG_light_grad_100_3 RG_light_iso_3"

say "=== physics-guided, all horizons: started ==="
run pairs_a $PY stage4_conditional/01_make_pairs.py --all_k --out_dir pairs_allk $G1 &
run pairs_b $PY stage4_conditional/01_make_pairs.py --all_k --out_dir pairs_allk $G2 &
wait
n=$(ls outputs/stage4/pairs_allk/*.npz 2>/dev/null | grep -vc '\.tmp\.' )
say "pairs_allk: $n / 16 experiments"
[ "$n" -eq 16 ] || { say "ABORT: missing pair files"; exit 1; }

[ -f $RUN/best.pt ] && [ -f $RUN/train_log.csv ] || run train $PY stage4_conditional/02_train.py --kind diffusion --film \
    --cond_v 2 --cfg_drop 0.15 --oversample_long --holdout -8 --steps 30000 --pairs_dir pairs_allk \
    --physics_cal outputs/stage5/physics_calibration.json --run_name diffusion_v2_phys_allk || exit 1
mkdir -p $IMP/C3; cp outputs/stage4/improve/C3/score.json $IMP/C3/
[ -f $IMP/PA/score.json ] || run score $PY stage4_conditional/05_score.py --run $RUN --guidance 1 2 --out $IMP/PA
run select $PY stage4_conditional/06_select.py --dir $IMP --baseline C3:2.0     # exit 1 = not better than C3
run stage5 $PY stage5_research/02_evaluate.py --holdout -8 --diffusion_run $RUN --unet_run outputs/stage4/unet_v2 \
    --guidance 2 --n_ens 1 --per_k_heldout 8 --out outputs/stage5_phys_allk
say "=== PHYSICS-GUIDED ALL-HORIZONS DONE ==="; touch "$LOG/PHYS_ALLK_DONE"
