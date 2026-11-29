#!/usr/bin/env bash
# Improvement round 2 (README §10.8): guidance schedule (#2) -> longer training (#3) -> wider context (#1),
# each judged on VALIDATION against the current best (C3 @ w=2); then final Stage 5 with ensemble forecasts (#4);
# then commit + push the results.
#     tmux new -s snow2 'bash run_improve2.sh'          progress: tail -f outputs/pipeline/improve2.log
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=outputs/pipeline; IMP=outputs/stage4/improve2
mkdir -p "$LOG" "$IMP"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/improve2.log"; }
run() { local name=$1; shift; say "START $name"; "$@" > "$LOG/improve2_$name.log" 2>&1; local rc=$?; say "END   $name (exit $rc)"; return $rc; }
V2="--kind diffusion --holdout -8 --film --cond_v 2 --cfg_drop 0.15 --oversample_long"
C3=outputs/stage4/diffusion_v2_long

say "=== improvement round 2 started ==="
[ -f $IMP/C3/score.json ] || { mkdir -p $IMP/C3; cp outputs/stage4/improve/C3/score.json $IMP/C3/; }   # baseline, already scored
run add_context $PY -u stage4_conditional/07_add_context.py            # skips experiments already done

# ---- #2 guidance schedule for C3 (scoring only)  ||  #3 continue training C3 for +30k steps ----
(
  [ -f $IMP/tune_C3/schedule.json ] || run tune_C3 $PY stage4_conditional/08_tune_guidance.py --run $C3 --out $IMP/tune_C3
  [ -f $IMP/C3s/score.json ] || run score_C3s $PY stage4_conditional/05_score.py --run $C3 --schedule $IMP/tune_C3/schedule.json --out $IMP/C3s --batch 16
) &
[ -f outputs/stage4/diffusion_v2_long60k/best.pt ] || run train_C4 $PY stage4_conditional/02_train.py $V2 \
    --init_from $C3/best.pt --steps 30000 --run_name diffusion_v2_long60k
wait
[ -f $IMP/C4/score.json ] || run score_C4 $PY stage4_conditional/05_score.py --run outputs/stage4/diffusion_v2_long60k \
    --guidance 2 --schedule $IMP/tune_C3/schedule.json --out $IMP/C4
run select_after_C4 $PY stage4_conditional/06_select.py --dir $IMP --baseline C3:2.0

# ---- #1 wider context: warm start from the better of C3 / C4 ----
parent=$($PY -c "import json; b=json.load(open('$IMP/best.json')); print(b['diffusion_run'] if b['candidate'] in ('C3','C3s','C4') else '$C3')")
say "context model warm-starts from $parent"
[ -f outputs/stage4/diffusion_v2_ctx/best.pt ] || run train_C5 $PY stage4_conditional/02_train.py $V2 --context \
    --init_from $parent/best.pt --steps 30000 --run_name diffusion_v2_ctx
[ -f $IMP/C5/score.json ] || run score_C5 $PY stage4_conditional/05_score.py --run outputs/stage4/diffusion_v2_ctx \
    --guidance 2 --schedule $IMP/tune_C3/schedule.json --out $IMP/C5
if run select_final $PY stage4_conditional/06_select.py --dir $IMP --baseline C3:2.0; then
    say "a round-2 candidate beat C3 @ w=2"
else
    say "no round-2 candidate beat C3 @ w=2 -> Stage 5 keeps C3 @ w=2"
fi

# ---- #4 final Stage 5 with ensemble forecasts (previous improved results kept in outputs/stage5/v2_models) ----
if [ -f outputs/stage5/summary.csv ] && [ ! -d outputs/stage5/v2_models ]; then
    mkdir -p outputs/stage5/v2_models
    mv outputs/stage5/per_cube.csv outputs/stage5/summary.csv outputs/stage5/metrics_vs_dt.png outputs/stage5/models_used.json \
       outputs/stage5/ssa_trajectories.png outputs/stage5/examples_*.png outputs/stage5/v2_models/ 2>/dev/null
    cp $LOG/improve_stage5_evaluate_v2.log outputs/stage5/v2_models/ 2>/dev/null
    say "previous Stage 5 results archived to outputs/stage5/v2_models/"
fi
if run stage5_final $PY stage5_research/02_evaluate.py --holdout -8 --best $IMP/best.json --n_ens 4 --per_k_heldout 8; then
    say "=== ROUND 2 + FINAL STAGE 5 DONE ==="; touch "$LOG/IMPROVE2_DONE"
else
    say "=== final Stage 5 FAILED, see $LOG/improve2_stage5_final.log ==="
fi

# ---- commit + push (as the repo's configured author; no co-author line) ----
git add -A
git commit -q -m "Improvement round 2: per-horizon guidance, longer training, wider-context model; final Stage 5 with ensemble forecasts" \
    && git push -q origin main && say "pushed to GitHub: $(git log --oneline -1)" || say "WARNING git commit/push failed"
