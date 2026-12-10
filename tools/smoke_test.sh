#!/usr/bin/env bash
# Full pipeline on the synthetic feature world, CPU only (~10 min on a laptop).
# Checks that everything runs; the numbers are NOT research results.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m bgom make-synthetic --out data/synthetic --n-train 300 --n-val 40 --n-probe 40
python -m bgom train-stage1 --config configs/synthetic_smoke.yaml --set output_dir=runs/syn_stage1 \
  stage1.max_steps=${S1_STEPS:-3000} data.seq_len=6 data.window_stride=3 data.batch_size=32 train.log_every=250
python -m bgom train --config configs/synthetic_smoke.yaml --set output_dir=runs/syn_bgom \
  model.stage1_ckpt=runs/syn_stage1/stage1_final.pt train.max_steps=${S2_STEPS:-1500}
python -m bgom eval-occlusion --ckpt runs/syn_bgom/final.pt --manifest data/synthetic/val/manifest.jsonl --out results/syn
python -m bgom eval-probe --ckpt runs/syn_bgom/final.pt --manifest data/synthetic/probe/manifest.jsonl --out results/syn --max-dt 10
