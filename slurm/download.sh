#!/usr/bin/env bash
# LOGIN NODE (needs internet; not a Slurm job), after setup_env.sh and setup_storage.sh.
# Long: run it so that closing SSH does not kill it:
#   nohup bash slurm/download.sh > logs/download.log 2>&1 &      (then: tail -f logs/download.log)
# Downloads IntPhys 2 (files already there are skipped), V-JEPA 2 / DINOv2 weights, the Kubric image.
set -eo pipefail
cd "$(dirname "$0")/.."
source slurm/cluster.env
load_env
export HF_HOME=$PWD/.cache/huggingface

# New huggingface_hub ships `hf`; older versions ship `huggingface-cli`; last resort: Python API.
hf_download() {  # repo_id [--repo-type dataset] [--local-dir DIR]
  if command -v hf >/dev/null; then hf download "$@"
  elif command -v huggingface-cli >/dev/null; then huggingface-cli download "$@"
  else python - "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
a = sys.argv[1:]
kw = {"repo_id": a[0]}
if "--repo-type" in a: kw["repo_type"] = a[a.index("--repo-type") + 1]
if "--local-dir" in a: kw["local_dir"] = a[a.index("--local-dir") + 1]
print(snapshot_download(**kw))
PY
  fi
}
# Always call it: files already downloaded are skipped, an interrupted download is completed.
hf_download facebook/IntPhys2 --repo-type dataset --local-dir data/IntPhys2
hf_download facebook/vjepa2-vitl-fpc64-256
hf_download facebook/dinov2-base           # only for ablation a8
echo "IntPhys2 videos: Main $(ls data/IntPhys2/Main/Videos | wc -l)/1012, HeldOut $(ls data/IntPhys2/HeldOut/Videos | wc -l)/344"

# Kubric image for Apptainer/Singularity
load_apptainer
if command -v apptainer >/dev/null; then C=apptainer; elif command -v singularity >/dev/null; then C=singularity; else
  echo "no apptainer/singularity on the login node: ask the admins, or render Kubric elsewhere"; exit 0; fi
mkdir -p containers
[ -f containers/kubruntu.sif ] || $C pull containers/kubruntu.sif docker://kubricdockerhub/kubruntu
echo "done"
