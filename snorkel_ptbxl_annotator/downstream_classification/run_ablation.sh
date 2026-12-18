#!/usr/bin/env bash
# usage:  bash run_ablation.sh                 # the classifier of the paper: 3 modes x 3 seeds
#         VARIANTS=all4_avg_linhead_sched_named MODES=full bash run_ablation.sh   # filtered classifier (Table 5)
#         SMOKE=1 bash run_ablation.sh        # 2-epoch dry run of everything first
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/opt/conda/bin/python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
VARIANTS=${VARIANTS:-"all4_avg_linhead_sched"}
MODES=${MODES:-"full noweak mask_only"}
SEEDS=${SEEDS:-"42 43 44"}
FLAG=""; [ "${SMOKE:-0}" = "1" ] && FLAG="--smoke"
for v in $VARIANTS; do
  for s in $SEEDS; do
    $PY train_ablation.py --variant "$v" --modes "${MODES// /,}" --seed "$s" $FLAG
    $PY eval_ablation.py  --variant "$v" --modes "${MODES// /,}" --seed "$s" $FLAG
  done
done
$PY summarize_ablation.py $FLAG
# ---------- faithfulness (deletion tests) + bootstrap confidence intervals ----------
FAITH_VARIANTS=${FAITH_VARIANTS:-"all4_avg_linhead_sched"}   # trained models to run the deletion tests on
REF=${REF:-"all4_avg_linhead_sched"}                         # reference for the paired differences
NBOOT=1000; [ "${SMOKE:-0}" = "1" ] && NBOOT=50
for s in $SEEDS; do
  for v in $FAITH_VARIANTS; do
    $PY faithfulness_ablation.py --variant "$v" --modes "${MODES// /,}" --seed "$s" $FLAG
    for m in $MODES; do
      $PY bootstrap_auc.py faithfulness --variant "$v" --mode "$m" --seed "$s" --n_boot $NBOOT $FLAG
    done
  done
  for m in $MODES; do                           # every variant vs REF, within each mode
    $PY bootstrap_auc.py ablation --modes "$m" --seed "$s" --ref "$REF" --n_boot $NBOOT $FLAG
  done
  if [ "$(wc -w <<< "$MODES")" -gt 1 ]; then    # REF across modes (full vs noweak vs mask_only)
    $PY bootstrap_auc.py ablation --modes "${MODES// /,}" --variants "$REF" --ref "$REF" \
        --ref_mode "${MODES%% *}" --seed "$s" --n_boot $NBOOT $FLAG
  fi
done