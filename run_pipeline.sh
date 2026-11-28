#!/usr/bin/env bash
# Unattended pipeline: Stage 3 validation -> all data -> Stage 4 training -> Stage 5 evaluation.
# Run inside tmux so it survives logouts:
#     tmux new -s snow 'bash run_pipeline.sh'          # attach later: tmux attach -t snow
# Progress:  tail -f outputs/pipeline/pipeline.log     (one log per step in outputs/pipeline/<step>.log)
# Safe to re-run: every step skips work that is already finished.
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=outputs/pipeline
mkdir -p "$LOG"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/pipeline.log"; }
run() {                                   # run <name> <command...>: log to $LOG/<name>.log, report exit code
    local name=$1; shift
    say "START $name"
    "$@" > "$LOG/$name.log" 2>&1
    local rc=$?
    say "END   $name (exit $rc)"
    return $rc
}

EXPS=(DF_light_grad_10_3 DF_light_grad_40_3 DF_light_grad_100_3 DF_light_iso_3 DF_light_iso_8 DH_light_iso_3
      FC_light_iso_3 RG_dense_grad_10_3 RG_dense_grad_40_3 RG_dense_grad_100_3 RG_light_grad_10_3
      RG_light_grad_10_8 RG_light_grad_10_17 RG_light_grad_40_3 RG_light_grad_40_8 RG_light_grad_40_17
      RG_light_grad_100_3 RG_light_grad_100_8 RG_light_grad_100_17 RG_light_iso_3)

say "=== pipeline started (pid $$) ==="

# ---- 1. Stage 3: rigorous validation of the unconditional v-model (GPU is free while data downloads) ----
if [ ! -f outputs/stage3/ddpm_uncond_v/validation/validation.json ]; then
    run stage3_validate $PY stage3_diffusion/04_validate.py --run outputs/stage3/ddpm_uncond_v --n 512
fi

# ---- 2. data: let any download / pair job started elsewhere finish, then (re)run both (finished work is skipped) ----
if pgrep -f "stage1_explore/00_download.py|stage4_conditional/01_make_pairs.py" > /dev/null; then
    say "waiting for download / pair-building jobs that are already running"
    while pgrep -f "stage1_explore/00_download.py|stage4_conditional/01_make_pairs.py" > /dev/null; do sleep 120; done
    say "those jobs finished"
fi
for e in "${EXPS[@]}"; do
    run "download_$e" $PY -u stage1_explore/00_download.py "$e" || say "WARNING download of $e failed"
done
run make_pairs $PY -u stage4_conditional/01_make_pairs.py || say "WARNING make_pairs exited with an error"
n=$(ls outputs/stage4/pairs/*.npz 2>/dev/null | grep -vc tmp)
say "pair files ready: $n / ${#EXPS[@]}"

# ---- 3. Stage 4 training (both models share the GPU) + physics calibration on the CPU, all in parallel ----
run train_diffusion $PY stage4_conditional/02_train.py --kind diffusion --holdout -8 &  P1=$!
run train_unet      $PY stage4_conditional/02_train.py --kind unet      --holdout -8 &  P2=$!
run calibrate_physics $PY stage5_research/01_calibrate_physics.py --holdout -8      &  P3=$!
wait $P1; wait $P2; wait $P3

# ---- 4. Stage 4 demo + Stage 5 evaluation ----
run stage4_demo    $PY stage4_conditional/03_demo.py --holdout -8
if run stage5_evaluate $PY stage5_research/02_evaluate.py --holdout -8; then
    say "=== PIPELINE DONE ==="; touch "$LOG/DONE"
else
    say "=== PIPELINE FINISHED WITH AN ERROR in stage5_evaluate (see $LOG/stage5_evaluate.log) ==="
fi
