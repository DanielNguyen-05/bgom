#!/usr/bin/env bash
# Train stage 2 for one (config, seed), then run every evaluation.
# Used as one line of a queue file (tools/make_ablation_queue.sh) and by tools/run_ablations_local.sh.
#   bash tools/run_one.sh main 0
#   bash tools/run_one.sh a2_r_sees_error 1
# name = "main" (configs/base.yaml) or a file name in configs/ablations/ without .yaml.
set -eo pipefail
NAME=$1; SEED=$2
if [ "$NAME" = main ]; then CFG=configs/base.yaml; else CFG=configs/ablations/$NAME.yaml; fi
S1=${STAGE1:-runs/stage1/stage1_final.pt}
[ "$NAME" = a8_dinov2 ] && S1=${STAGE1_DINOV2:-runs/stage1_dinov2/stage1_final.pt}
OUT=runs/$NAME/seed$SEED; RES=results/$NAME/seed$SEED
mkdir -p "$OUT"
if [ ! -f "$OUT/final.pt" ]; then
  python -m bgom train --config "$CFG" --set output_dir="$OUT" seed="$SEED" model.stage1_ckpt="$S1" \
    data.num_workers=${NUM_WORKERS:-8} ${EXTRA:-}
fi
bash tools/eval_all.sh "$OUT/final.pt" "$RES"
echo "done: $NAME seed $SEED"
