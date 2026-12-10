#!/bin/bash
# kind: gpu
# about: run a queue file line by line on one GPU (ablations, extra trainings, evals)
# params: QUEUE STAGE1 STAGE1_DINOV2 EXTRA KUBRIC_TEST KUBRIC_PROBE IP2_MAN IP2_META
#SBATCH --job-name=bgom_queue
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --signal=B:USR1@300
#   QUEUE=queues/ablations_a.txt bash slurm/submit.sh queue
# Lines already done are skipped, failed lines are logged and skipped, the GPU is checked first,
# and the job resubmits itself at the 2-day limit. See tools/run_queue.sh.
source slurm/common.sh
: "${QUEUE:?set QUEUE=queues/<file>.txt}"
export GPU_CHECK=1 NUM_WORKERS
run_resumable bash tools/run_queue.sh "$QUEUE"
