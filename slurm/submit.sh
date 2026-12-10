#!/usr/bin/env bash
# Submit one job from slurm/jobs/ with the settings of slurm/cluster.env.
#
#   bash slurm/submit.sh                       # list the jobs
#   bash slurm/submit.sh test
#   OUT=runs/bgom_main bash slurm/submit.sh stage2
#   QUEUE=queues/ablations_a.txt bash slurm/submit.sh queue
#   bash slurm/submit.sh stage2 --dependency=afterok:12345     # extra sbatch options go last
#
# Job parameters are environment variables (OUT=..., EXTRA=...). They are also written to
# logs/resubmit/<job>_<time>.sh, which the job runs by itself when it hits the 2-day limit.
# Guards (cluster rules): no job arrays, at most MAX_JOBS of your jobs in the queue (FORCE=1 to override).
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/cluster.env

if [ $# -lt 1 ]; then
  echo "usage: [PARAM=value ...] bash slurm/submit.sh <job> [sbatch options]"; echo "jobs:"
  for f in slurm/jobs/*.sbatch; do
    printf "  %-17s %s\n" "$(basename "$f" .sbatch)" "$(sed -n 's/^# about: //p' "$f")"
    params=$(sed -n 's/^# params: //p' "$f"); [ -n "$params" ] && printf "  %-17s params: %s\n" "" "$params"
  done
  exit 1
fi
JOB=$1; shift
FILE=slurm/jobs/$JOB.sbatch
[ -f "$FILE" ] || { echo "unknown job '$JOB' (run without arguments to list jobs)"; exit 1; }

for a in "$@"; do
  case $a in --array*|-a)
    echo "job arrays count as mass submission on this cluster: put the commands in a queue file instead"
    echo "(see docs/slurm.md, 'Hàng đợi')"; exit 1 ;;
  esac
done
if [ "${FORCE:-0}" != 1 ] && command -v squeue >/dev/null; then
  n=$(squeue -h -u "$USER" | wc -l)
  if [ "$n" -ge "${MAX_JOBS:-2}" ]; then
    echo "you already have $n job(s) in the queue (limit $MAX_JOBS running at once): wait, or FORCE=1"; exit 1
  fi
fi

KIND=$(sed -n 's/^# kind: //p' "$FILE")
opts=()
if [ "$KIND" = cpu ]; then
  opts+=(--partition="$CPU_PARTITION")
else
  opts+=(--partition="$GPU_PARTITION" --gres="$GPU_GRES")
  # shellcheck disable=SC2206
  [ -n "${GPU_SBATCH_ARGS:-}" ] && opts+=($GPU_SBATCH_ARGS)
fi
[ -n "${ACCOUNT:-}" ] && opts+=(--account="$ACCOUNT")
[ -n "${QOS:-}" ] && opts+=(--qos="$QOS")

# Resubmit file: same job, same parameters, same extra options.
mkdir -p logs/resubmit
RES=$PWD/logs/resubmit/${JOB}_$(date +%Y%m%d_%H%M%S)_$$.sh
{
  echo '#!/usr/bin/env bash'
  echo "cd $(printf %q "$PWD")"
  for v in $(sed -n 's/^# params: //p' "$FILE"); do
    [ -n "${!v:-}" ] && echo "export $v=$(printf %q "${!v}")"
  done
  printf 'FORCE=1 exec bash slurm/submit.sh %q' "$JOB"
  for a in "$@"; do case $a in --dependency*) ;; *) printf ' %q' "$a" ;; esac; done   # old dependency is done
  echo
} > "$RES"
opts+=(--export=ALL,BGOM_RESUBMIT="$RES")

# shellcheck disable=SC2086
set -x
sbatch "${opts[@]}" ${EXTRA_SBATCH_ARGS:-} "$@" "$FILE"
