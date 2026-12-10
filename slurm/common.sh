# Sourced at the top of every job in slurm/jobs/. Nothing cluster-specific here: see cluster.env.
set -eo pipefail          # (no -u: conda activate scripts use unset variables)
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"      # submit.sh always submits from the repo root
source slurm/cluster.env
load_env

# Compute nodes may have no internet: use the cache filled by slurm/download.sh on the login node.
export HF_HOME=${HF_HOME:-$PWD/.cache/huggingface}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export WANDB_MODE=${WANDB_MODE:-offline}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONUNBUFFERED=1
NUM_WORKERS=$(( ${SLURM_CPUS_PER_TASK:-8} / 2 ))
mkdir -p logs
# Record where and with what the job ran (A100-SXM4 vs A100-PCIe differ in speed).
echo "[$(date)] job ${SLURM_JOB_ID:-local} (${SLURM_JOB_NAME:-}) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu ok' if torch.cuda.is_available() else 'no gpu')"

# run_resumable CMD...
#   Runs CMD. If Slurm warns that the time limit is close (USR1, see `#SBATCH --signal=B:USR1@300`),
#   stops CMD and resubmits this job with the same parameters (from a clean environment, as the
#   cluster guide recommends). The training code then resumes from its last checkpoint.
_bgom_resubmit() {
  echo "[$(date)] time limit close: stopping and resubmitting"
  kill -TERM -- "-$BGOM_PID" 2>/dev/null || true
  wait "$BGOM_PID" 2>/dev/null || true
  if [ -n "${BGOM_RESUBMIT:-}" ] && [ -f "$BGOM_RESUBMIT" ]; then
    env -i HOME="$HOME" USER="$USER" PATH=/usr/bin:/bin bash "$BGOM_RESUBMIT"
  else
    echo "no resubmit file (job not submitted with slurm/submit.sh): resubmit by hand"
  fi
  exit 0
}
run_resumable() {
  trap _bgom_resubmit USR1
  setsid "$@" &
  BGOM_PID=$!
  local rc=0
  wait "$BGOM_PID" || rc=$?
  trap - USR1
  return $rc
}
