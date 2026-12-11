#!/usr/bin/env bash
# LOGIN NODE, once: create the conda env of slurm/cluster.env and install everything.
#   bash slurm/setup_env.sh
# Needs Miniconda in $CONDA_ROOT first (docs/slurm.md, step 0).
set -eo pipefail
cd "$(dirname "$0")/.."
source slurm/cluster.env
[ -f "$CONDA_ROOT/etc/profile.d/conda.sh" ] || { echo "no Miniconda in $CONDA_ROOT: install it first (docs/slurm.md)"; exit 1; }
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true
# The env may live outside $CONDA_ROOT/envs (envs_dirs in ~/.condarc), so test by activating it.
if ! conda activate "$CONDA_ENV" 2>/dev/null; then
  conda create -n "$CONDA_ENV" python=3.12 -y
  conda activate "$CONDA_ENV"
fi
echo "python: $(which python)"
pip install -r requirements.txt
pip install -e . --no-deps
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"   # expect 2.7.1+cu118 11.8
python -c "import transformers; print('transformers', transformers.__version__)"
