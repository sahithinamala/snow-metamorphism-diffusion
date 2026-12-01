#!/usr/bin/env bash
# README §14 "next steps", run unattended:
#   A. Stage 3 v2: unconditional diffusion on ALL 16 training experiments, larger (256-ch bottleneck, FiLM), longer
#      -> rigorous validation (04_validate)  -> B. warm-start Stage 4 from it (C3 recipe) -> validation score vs C3
#   C. a second held-out split: gradient 40 K/m (diffusion + U-Net + physics trained without it) -> Stage 5 on it
#   D. autoregressive rollouts (24 x 4 h) vs direct prediction on the held-out -8 °C cubes
#   (settling analysis: stage5_research/04_settling.py, CPU, run separately)
#     tmux new -s snow3 'bash run_next.sh'        progress: tail -f outputs/pipeline/next.log
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=outputs/pipeline; mkdir -p "$LOG"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/next.log"; }
run() { local name=$1; shift; say "START $name"; "$@" > "$LOG/next_$name.log" 2>&1; local rc=$?; say "END   $name (exit $rc)"; return $rc; }
V2="--kind diffusion --film --cond_v 2 --cfg_drop 0.15 --oversample_long"
S3=outputs/stage3/ddpm_v2_all
IMP=outputs/stage4/improve3

say "=== next steps started ==="
# ---- A + B: Stage 3 v2 -> warm-started Stage 4 ----
(
  [ -f outputs/stage3/cubes_holdout-8.npz ] || run make_cubes $PY stage3_diffusion/05_make_multi_cubes.py --holdout -8
  [ -f $S3/train_log.csv ] || run train_stage3_v2 $PY stage3_diffusion/02_train_ddpm.py --data outputs/stage3/cubes_holdout-8.npz \
      --ch 32,64,128,256 --film --steps 40000 --out $S3
  run validate_stage3_v2 $PY stage3_diffusion/04_validate.py --run $S3 --data outputs/stage3/cubes_holdout-8.npz --n 512 &
  [ -f outputs/stage4/diffusion_v2_s3init/best.pt ] || run train_s3init $PY stage4_conditional/02_train.py $V2 --holdout -8 \
      --init_from $S3/last.pt --steps 30000 --run_name diffusion_v2_s3init
  mkdir -p $IMP/C3; cp outputs/stage4/improve/C3/score.json $IMP/C3/
  [ -f $IMP/S/score.json ] || run score_s3init $PY stage4_conditional/05_score.py --run outputs/stage4/diffusion_v2_s3init \
      --guidance 2 --out $IMP/S
  run select_s3init $PY stage4_conditional/06_select.py --dir $IMP --baseline C3:2.0
  wait
) &
# ---- C: held-out gradient 40 K/m ----
(
  run physics_grad40 $PY stage5_research/01_calibrate_physics.py --holdout grad:40 --out outputs/stage5_grad40
  [ -f outputs/stage4/unet_v2_grad40/best.pt ] || run train_unet_grad40 $PY stage4_conditional/02_train.py --kind unet \
      --holdout grad:40 --film --cond_v 2 --run_name unet_v2_grad40 &
  [ -f outputs/stage4/diffusion_v2_grad40/best.pt ] || run train_diffusion_grad40 $PY stage4_conditional/02_train.py $V2 \
      --holdout grad:40 --steps 30000 --run_name diffusion_v2_grad40
  wait
  run stage5_grad40 $PY stage5_research/02_evaluate.py --holdout grad:40 --diffusion_run outputs/stage4/diffusion_v2_grad40 \
      --unet_run outputs/stage4/unet_v2_grad40 --guidance 2 --n_ens 1 --per_k_heldout 8 \
      --physics outputs/stage5_grad40/physics_calibration.json --out outputs/stage5_grad40
) &
# ---- D: rollouts ----
run rollout $PY stage5_research/03_rollout.py --per_exp 12 &
wait
say "=== NEXT STEPS DONE ==="; touch "$LOG/NEXT_DONE"
