#!/bin/bash
# kind: gpu
# about: every evaluation of one checkpoint (Kubric occlusion, belief probe, IntPhys 2)
# params: CKPT RES
#SBATCH --job-name=bgom_eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#   CKPT=runs/bgom_main/final.pt RES=results/bgom_main bash slurm/submit.sh eval
source slurm/common.sh
bash tools/eval_all.sh "${CKPT:-runs/bgom_main/final.pt}" "${RES:-results/bgom_main}"
