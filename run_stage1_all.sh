#!/usr/bin/env bash
# Stage 1 on every experiment (waits for each download), 3 at a time, then the cross-experiment comparison.
#     tmux new-window -t snow -n stage1 'bash run_stage1_all.sh'
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=outputs/pipeline; mkdir -p "$LOG"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/stage1_all.log"; }

one() {
    n=$1
    while [ ! -d "/home/ubuntu/us-west-3-fs/sahithi/_exp/data/${n}_seg/${n}_seg.zarr/array" ] || \
          [ -e "/home/ubuntu/us-west-3-fs/sahithi/_exp/data/${n}_seg.zarr.zip" ]; do sleep 120; done
    if [ -f "outputs/stage1/$n/metrics.csv" ]; then echo "[skip] $n"; return; fi
    $PY stage1_explore/02_visualize.py "$n" > "$LOG/stage1_$n.log" 2>&1 && \
    $PY stage1_explore/03_metrics.py   "$n" >> "$LOG/stage1_$n.log" 2>&1 && \
    $PY stage1_explore/04_render3d.py  "$n" >> "$LOG/stage1_$n.log" 2>&1
    echo "[$(date '+%F %T')] stage1 $n exit $?" | tee -a "$LOG/stage1_all.log"
}
export -f one; export PY LOG

say "START stage1 on all experiments"
printf "%s\n" DF_light_grad_10_3 DF_light_grad_40_3 DF_light_grad_100_3 DF_light_iso_3 DF_light_iso_8 DH_light_iso_3 \
    FC_light_iso_3 RG_light_grad_10_8 RG_light_grad_40_8 RG_light_grad_100_8 RG_light_grad_40_3 RG_light_grad_10_3 \
    RG_light_grad_100_3 RG_light_grad_10_17 RG_light_grad_40_17 RG_light_grad_100_17 RG_light_iso_3 \
    RG_dense_grad_10_3 RG_dense_grad_40_3 RG_dense_grad_100_3 \
  | xargs -P 3 -I{} bash -c 'one {}'
say "comparison"
$PY stage1_explore/05_compare.py > "$LOG/stage1_compare.log" 2>&1
say "END stage1 all (exit $?)"
