#!/bin/bash
# kind: gpu
# about: stage 1 (slot reader); resumes from runs/stage1/stage1_last.pt
# params: EXTRA
#SBATCH --job-name=bgom_stage1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --signal=B:USR1@300
#   bash slurm/submit.sh stage1
#   EXTRA="stage1.max_steps=200000" bash slurm/submit.sh stage1
# Watch attn_max in runs/stage1/train.log: it must rise clearly above 1/K.
source slurm/common.sh
run_resumable python -m bgom train-stage1 --config configs/stage1.yaml \
  --set data.train_manifest=data/features/kubric_train/manifest.jsonl data.num_workers=$NUM_WORKERS ${EXTRA:-}
