#!/usr/bin/env bash
# Print a queue file of trainings + evaluations (one `tools/run_one.sh <config> <seed>` per line).
#   bash tools/make_ablation_queue.sh > queues/ablations.txt                    # main + 15 ablations x 3 seeds
#   ONLY="main a2_r_sees_error" SEEDS="0" bash tools/make_ablation_queue.sh > queues/first.txt
#   PARTS=2 PART=0 bash tools/make_ablation_queue.sh > queues/ablations_a.txt    # split over the 2 allowed jobs
#   PARTS=2 PART=1 bash tools/make_ablation_queue.sh > queues/ablations_b.txt
# Then:  QUEUE=queues/ablations_a.txt bash slurm/submit.sh queue
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"0 1 2"}
CONFIGS=${ONLY:-"main $(cd configs/ablations && ls *.yaml | sed 's/.yaml$//' | tr '\n' ' ')"}
PARTS=${PARTS:-1}; PART=${PART:-0}
i=0
# seed-major order: every config gets seed 0 before any config gets seed 1 (early, comparable results)
for s in $SEEDS; do for c in $CONFIGS; do
  if [ $((i % PARTS)) -eq "$PART" ]; then echo "bash tools/run_one.sh $c $s"; fi
  i=$((i + 1))
done; done
