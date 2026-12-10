#!/bin/bash
# kind: gpu
# about: stage 2 (BGOM); resumes from $OUT/last.pt
# params: CONFIG OUT STAGE1 EXTRA
#SBATCH --job-name=bgom_stage2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --signal=B:USR1@300
#   Short trial:  OUT=runs/bgom_try EXTRA="train.max_steps=2000 train.eval_every=500" bash slurm/submit.sh stage2
#   Full run:     OUT=runs/bgom_main bash slurm/submit.sh stage2
#   Other config: CONFIG=configs/ablations/a2_r_sees_error.yaml OUT=runs/a2 bash slurm/submit.sh stage2
source slurm/common.sh
CONFIG=${CONFIG:-configs/base.yaml}
OUT=${OUT:-runs/bgom_main}
STAGE1=${STAGE1:-runs/stage1/stage1_final.pt}
run_resumable python -m bgom train --config "$CONFIG" \
  --set model.stage1_ckpt="$STAGE1" output_dir="$OUT" data.num_workers=$NUM_WORKERS ${EXTRA:-}
