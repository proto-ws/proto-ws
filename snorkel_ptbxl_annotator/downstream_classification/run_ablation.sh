#!/usr/bin/env bash
# usage:  VARIANTS="qrs st prav all_full" MODES="full" SEEDS="42" bash run_ablation.sh
#         SMOKE=1 bash run_ablation.sh        # 2-epoch dry run of everything first
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/opt/conda/bin/python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
VARIANTS=${VARIANTS:-"qrs st prav qrs_st_avg qrs_prav_avg st_prav_avg all_avg all_full all_nofusion all_norouter all_noproto"}
MODES=${MODES:-"full"}
SEEDS=${SEEDS:-"42"}
FLAG=""; [ "${SMOKE:-0}" = "1" ] && FLAG="--smoke"
for v in $VARIANTS; do
  for s in $SEEDS; do
    $PY train_ablation.py --variant "$v" --modes "${MODES// /,}" --seed "$s" $FLAG
    $PY eval_ablation.py  --variant "$v" --modes "${MODES// /,}" --seed "$s" $FLAG
  done
done
$PY summarize_ablation.py $FLAG
# ---------- faithfulness (deletion tests) + bootstrap confidence intervals ----------
FAITH_VARIANTS=${FAITH_VARIANTS:-"all_full"}   # trained models to run the deletion tests on
REF=${REF:-"all_full"}                         # reference for the paired differences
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
  if [ "$(wc -w <<< "$MODES")" -gt 1 ]; then    # REF across modes (full vs no_mask vs mask_only)
    $PY bootstrap_auc.py ablation --modes "${MODES// /,}" --variants "$REF" --ref "$REF" \
        --ref_mode "${MODES%% *}" --seed "$s" --n_boot $NBOOT $FLAG
  fi
done