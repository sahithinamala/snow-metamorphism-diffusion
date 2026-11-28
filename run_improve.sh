#!/usr/bin/env bash
# Improve Stage 4 in a loop (stop at the first candidate that is better on VALIDATION), then redo Stage 5.
#     tmux new-window -t snow -n improve 'bash run_improve.sh'
# Progress: tail -f outputs/pipeline/improve.log       Decision rule: stage4_conditional/06_select.py
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=outputs/pipeline; IMP=outputs/stage4/improve
mkdir -p "$LOG" "$IMP"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/improve.log"; }
run() { local name=$1; shift; say "START $name"; "$@" > "$LOG/improve_$name.log" 2>&1; local rc=$?; say "END   $name (exit $rc)"; return $rc; }
V2="--kind diffusion --holdout -8 --film --cond_v 2 --cfg_drop 0.15"

say "=== Stage 4 improvement loop started ==="

# ---- 0. let the running Stage 5 (v1 models) finish; keep its results as the 'before' reference ----
if pgrep -f "stage5_research/02_evaluate.py" > /dev/null; then
    say "waiting for the running Stage 5 evaluation (v1 models) to finish"
    while pgrep -f "stage5_research/02_evaluate.py" > /dev/null; do sleep 60; done
fi
if [ -f outputs/stage5/summary.csv ] && [ ! -d outputs/stage5/v1_models ]; then
    mkdir -p outputs/stage5/v1_models
    mv outputs/stage5/per_cube.csv outputs/stage5/summary.csv outputs/stage5/metrics_vs_dt.png \
       outputs/stage5/ssa_trajectories.png outputs/stage5/examples_*.png outputs/stage5/v1_models/ 2>/dev/null
    cp $LOG/stage5_evaluate.log outputs/stage5/v1_models/ 2>/dev/null
    say "Stage 5 results of the v1 models archived to outputs/stage5/v1_models/"
fi

# ---- round 1: two diffusion variants + an upgraded U-Net, trained together; baseline scored meanwhile ----
[ -f outputs/stage4/diffusion_v2/best.pt ]     || { run train_C1 $PY stage4_conditional/02_train.py $V2 --steps 30000 --run_name diffusion_v2 & }
[ -f outputs/stage4/diffusion_v2_long/best.pt ] || { run train_C3 $PY stage4_conditional/02_train.py $V2 --oversample_long --steps 30000 --run_name diffusion_v2_long & }
[ -f outputs/stage4/unet_v2/best.pt ]          || { run train_unet_v2 $PY stage4_conditional/02_train.py --kind unet --holdout -8 --film --cond_v 2 --steps 10000 --run_name unet_v2 & }
[ -f $IMP/C0/score.json ] || run score_C0 $PY stage4_conditional/05_score.py --run outputs/stage4/diffusion_holdout-8 --guidance 1 --out $IMP/C0 --batch 16   # small batch: shares the GPU with 3 trainings
wait
[ -f $IMP/C1/score.json ] || run score_C1 $PY stage4_conditional/05_score.py --run outputs/stage4/diffusion_v2      --guidance 1 2 --out $IMP/C1
[ -f $IMP/C3/score.json ] || run score_C3 $PY stage4_conditional/05_score.py --run outputs/stage4/diffusion_v2_long --guidance 1 2 --out $IMP/C3
if run select_round1 $PY stage4_conditional/06_select.py; then
    say "round 1 produced a better model -> stop the loop"
else
    # ---- round 2: wider network, trained longer, on the better round-1 recipe ----
    best1=$($PY -c "import json; t=json.load(open('$IMP/best.json'))['table']; r=[x for x in t if x['candidate'] in ('C1','C3')]; print(max(r, key=lambda x: (x['consistency'], x['composite']))['candidate'])")
    extra=""; [ "$best1" = "C3" ] && extra="--oversample_long"
    say "round 1 not better than C0; round 2 = recipe of $best1 + wider network (48-96-192-256) + 50k steps"
    [ -f outputs/stage4/diffusion_v2_wide/best.pt ] || run train_C2 $PY stage4_conditional/02_train.py $V2 $extra --ch 48,96,192,256 --steps 50000 --run_name diffusion_v2_wide
    [ -f $IMP/C2/score.json ] || run score_C2 $PY stage4_conditional/05_score.py --run outputs/stage4/diffusion_v2_wide --guidance 1 2 --out $IMP/C2
    if run select_round2 $PY stage4_conditional/06_select.py; then
        say "round 2 produced a better model"
    else
        say "no candidate beat the baseline after 2 rounds -> Stage 5 uses the best available (see best.json)"
    fi
fi

# ---- Stage 5 with the selected models ----
if run stage5_evaluate_v2 $PY stage5_research/02_evaluate.py --holdout -8 --n_ens 2 --per_k_heldout 12; then
    say "=== IMPROVEMENT LOOP + STAGE 5 DONE ==="; touch "$LOG/IMPROVE_DONE"
else
    say "=== Stage 5 FAILED, see $LOG/improve_stage5_evaluate_v2.log ==="
fi
