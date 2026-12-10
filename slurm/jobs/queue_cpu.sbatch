#!/bin/bash
# kind: cpu
# about: run a queue file line by line without a GPU (Kubric rendering)
# params: QUEUE SIF
#SBATCH --job-name=bgom_cpuq
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --signal=B:USR1@300
#   QUEUE=queues/kubric_test.txt bash slurm/submit.sh queue_cpu
# Counts towards the 2-jobs limit like any other job.
source slurm/common.sh
load_apptainer
: "${QUEUE:?set QUEUE=queues/<file>.txt}"
export GPU_CHECK=0
run_resumable bash tools/run_queue.sh "$QUEUE"
