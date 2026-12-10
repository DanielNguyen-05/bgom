#!/bin/bash
# kind: gpu
# about: check CUDA/torch, run the unit tests, extract features of 5 IntPhys 2 videos
#SBATCH --job-name=bgom_test
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#   bash slurm/submit.sh test        -> logs/bgom_test_<id>.out
source slurm/common.sh
python -c "import torch; x=torch.randn(64,64,device='cuda',dtype=torch.bfloat16); print('bf16 matmul ok', (x@x).float().abs().sum().item() > 0, torch.cuda.get_device_name(0))"
python -m pytest -q
python - <<'PY'
import json
from bgom.data.intphys2 import video_list_for_extraction
v = video_list_for_extraction("data/IntPhys2", "Main")[:5]
open("data/ip2_try.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in v))
PY
python -m bgom extract --videos data/ip2_try.jsonl --out data/features/try --fps 8
python -c "import numpy as np,glob; [print(f, np.load(f).shape) for f in sorted(glob.glob('data/features/try/feats/*.npy'))]"
echo "OK: expect shapes (T, 256, 1024)"
