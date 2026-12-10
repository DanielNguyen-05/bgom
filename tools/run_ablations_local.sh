#!/usr/bin/env bash
# For one machine WITHOUT Slurm (on the cluster use a queue job: docs/slurm.md).
# Main model + every ablation, 3 seeds each; several small BGOM runs can share one GPU.
#   STAGE1=runs/stage1/stage1_final.pt PARALLEL=2 bash tools/run_ablations_local.sh
#   ONLY="a2_r_sees_error a5_occ_none" SEEDS="0" bash tools/run_ablations_local.sh
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"0 1 2"}
PARALLEL=${PARALLEL:-2}
CONFIGS=${ONLY:-"main $(cd configs/ablations && ls *.yaml | sed 's/.yaml$//' | tr '\n' ' ')"}
mkdir -p runs results
for c in $CONFIGS; do for s in $SEEDS; do echo "$c $s"; done; done \
  | xargs -P "$PARALLEL" -L 1 bash -c 'mkdir -p runs/$0; bash tools/run_one.sh "$0" "$1" > "runs/$0/seed$1.log" 2>&1 || echo "failed: $0 seed $1"'
python -m bgom summarize --results results --out results/summary.md
