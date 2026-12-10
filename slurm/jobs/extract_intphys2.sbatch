#!/bin/bash
# kind: gpu
# about: IntPhys 2 features (Main + Debug), then the V-JEPA 2 predictor baseline
#SBATCH --job-name=bgom_ip2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --signal=B:USR1@300
#   bash slurm/submit.sh extract_intphys2
# Resumable: finished videos are skipped.
source slurm/common.sh
run_resumable bash -c '
for split in Main Debug; do
  python -m bgom extract --intphys2-root data/IntPhys2 --split $split \
      --out data/features/intphys2_$(echo $split | tr A-Z a-z) --fps 8 --skip-existing
done
python -m bgom eval-vjepa2 --intphys2-root data/IntPhys2 --split Main --out results/vjepa2_baseline --fps 8'
