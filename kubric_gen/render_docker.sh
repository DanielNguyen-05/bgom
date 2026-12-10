#!/usr/bin/env bash
# Render a split on a machine WITH Docker (not the cluster: there use a queue_cpu job, docs/slurm.md).
#   JOBS=16 bash kubric_gen/render_docker.sh test 100000 1400
set -euo pipefail
cd "$(dirname "$0")/.."
SPLIT=$1
JOBS=${JOBS:-8}
bash kubric_gen/list_jobs.sh "$@" | RUNTIME=docker xargs -P "$JOBS" -I{} bash -c '{} > /dev/null 2>&1 || echo "failed: {}"'
python -m bgom make-video-list --root "${OUT:-data/kubric/$SPLIT}" --kubric --out "${OUT:-data/kubric/$SPLIT}/videos.jsonl"
