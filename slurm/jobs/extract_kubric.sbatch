#!/bin/bash
# kind: gpu
# about: Kubric features + labels of one split (needs data/kubric/$SPLIT/videos.jsonl)
# params: SPLIT
#SBATCH --job-name=bgom_kfeat
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --signal=B:USR1@300
#   SPLIT=test bash slurm/submit.sh extract_kubric
# Resumable: finished clips are skipped, and the job resubmits itself at the time limit.
source slurm/common.sh
: "${SPLIT:?set SPLIT=train|val|test|probe}"
run_resumable python -m bgom extract --videos data/kubric/$SPLIT/videos.jsonl --out data/features/kubric_$SPLIT \
    --fps 8 --source-fps 8 --kubric-labels --skip-existing
