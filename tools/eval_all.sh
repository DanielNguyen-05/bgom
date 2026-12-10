#!/usr/bin/env bash
# Every evaluation of one checkpoint. Used by slurm/jobs/eval.sbatch and tools/run_one.sh.
#   bash tools/eval_all.sh runs/bgom_main/final.pt results/bgom_main
# Evaluations whose feature manifest does not exist yet are skipped (with a message).
set -eo pipefail
CKPT=$1; RES=$2
KUBRIC_TEST=${KUBRIC_TEST:-data/features/kubric_test/manifest.jsonl}
KUBRIC_PROBE=${KUBRIC_PROBE:-data/features/kubric_probe/manifest.jsonl}
IP2_MAN=${IP2_MAN:-data/features/intphys2_main/manifest.jsonl}
IP2_META=${IP2_META:-data/IntPhys2/Main/metadata.csv}
mkdir -p "$RES"
if [ -f "$KUBRIC_TEST" ]; then python -m bgom eval-occlusion --ckpt "$CKPT" --manifest "$KUBRIC_TEST" --out "$RES/kubric"
else echo "skip eval-occlusion: no $KUBRIC_TEST"; fi
if [ -f "$KUBRIC_PROBE" ]; then python -m bgom eval-probe --ckpt "$CKPT" --manifest "$KUBRIC_PROBE" --out "$RES/probe"
else echo "skip eval-probe: no $KUBRIC_PROBE"; fi
if [ -f "$IP2_MAN" ]; then python -m bgom eval-intphys2 --ckpt "$CKPT" --manifest "$IP2_MAN" --metadata "$IP2_META" --out "$RES/intphys2"
else echo "skip eval-intphys2: no $IP2_MAN"; fi
