#!/usr/bin/env bash
# Print one render command per clip of a split (a queue file, see tools/run_queue.sh).
#   bash kubric_gen/list_jobs.sh test 100000 2      > queues/kubric_try.txt     # 2 seeds x 4 variants
#   bash kubric_gen/list_jobs.sh train 0 15000      > queues/kubric_train.txt   # possible + open_possible
#   bash kubric_gen/list_jobs.sh val 90000 300      > queues/kubric_val.txt     # matched VoE pairs
#   bash kubric_gen/list_jobs.sh test 100000 1400   > queues/kubric_test.txt    # VoE pairs, tau grid
#   bash kubric_gen/list_jobs.sh probe 200000 500   > queues/kubric_probe.txt   # belief-probe pairs
set -euo pipefail
SPLIT=$1; START=$2; COUNT=$3
OUT=${OUT:-data/kubric/$SPLIT}
TAUS=(0.5 1 2 3 4 6 8)
for ((i=0; i<COUNT; i++)); do
  seed=$((START + i))
  case $SPLIT in
    train) if (( i % 5 == 0 )); then echo "bash kubric_gen/render_one.sh $OUT $seed open_possible"
           else echo "bash kubric_gen/render_one.sh $OUT $seed possible"; fi ;;
    test|val) tau=${TAUS[$((i % ${#TAUS[@]}))]}
           for v in possible vanish open_possible open_vanish; do echo "bash kubric_gen/render_one.sh $OUT $seed $v $tau"; done ;;
    probe) for v in probe_present probe_absent; do echo "bash kubric_gen/render_one.sh $OUT $seed $v"; done ;;
    *) echo "unknown split $SPLIT" >&2; exit 1 ;;
  esac
done
