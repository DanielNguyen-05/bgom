#!/usr/bin/env bash
# Run a queue file: one shell command per line, in order, one at a time (one job, one GPU).
#   bash tools/run_queue.sh queues/ablations_a.txt
#
# - Lines listed in <queue>.done are skipped, so a resubmitted job continues where it stopped
#   (a line interrupted by the time limit is not marked done: it runs again and resumes from its checkpoint).
# - A line that fails is appended to <queue>.failed, logged as FAILED, and the next line runs.
#   Failed lines are skipped on later runs too: delete them from <queue>.failed to retry them.
# - GPU_CHECK=1: test the GPU before the first line and after every failure; stop (exit 3) if it is
#   broken, instead of failing through the whole list.
# Empty lines and lines starting with # are ignored. Commands run from the repo root.
set -uo pipefail
cd "$(dirname "$0")/.."
Q=$1; DONE=$Q.done; FAILED=$Q.failed
[ -f "$Q" ] || { echo "no queue file $Q"; exit 1; }
touch "$DONE" "$FAILED"

gpu_ok() {
  python -c "import torch; assert torch.cuda.is_available(); x=torch.ones(512,512,device='cuda'); assert (x@x).sum().item() == 512**3" \
    >/dev/null 2>&1
}
stamp() { date '+%F %T'; }
if [ "${GPU_CHECK:-0}" = 1 ] && ! gpu_ok; then echo "[$(stamp)] GPU check failed on $(hostname): stopping"; exit 3; fi

total=$(grep -cvE '^[[:space:]]*(#|$)' "$Q" || true)
n_ok=0; n_fail=0
while IFS= read -r line <&3; do
  [[ "$line" =~ ^[[:space:]]*(#|$) ]] && continue
  if grep -qxF -- "$line" "$DONE" || grep -qxF -- "$line" "$FAILED"; then continue; fi
  echo "[$(stamp)] RUN    $line"
  if bash -c "$line" < /dev/null; then
    echo "$line" >> "$DONE"; n_ok=$((n_ok + 1))
    echo "[$(stamp)] DONE   $line"
  else
    rc=$?
    echo "$line" >> "$FAILED"; n_fail=$((n_fail + 1))
    echo "[$(stamp)] FAILED (exit $rc) $line"
    if [ "${GPU_CHECK:-0}" = 1 ] && ! gpu_ok; then echo "[$(stamp)] GPU broken after a failure: stopping"; exit 3; fi
  fi
done 3< "$Q"
echo "[$(stamp)] queue $Q finished: $n_ok done and $n_fail failed in this run;" \
     "$(wc -l < "$DONE") done / $(wc -l < "$FAILED") failed / $total total overall"
