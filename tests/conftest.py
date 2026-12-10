import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bgom.config import load_config  # noqa: E402


@pytest.fixture
def tiny_cfg():
    cfg = load_config(os.path.join(ROOT, "configs", "base.yaml"), [
        "data.feature_dim=16", "data.grid=[4,8]", "model.num_slots=4", "model.slot_dim=16",
        "model.footprint_dim=16", "model.head_hidden=32", "model.dynamics.width=32",
        "model.dynamics.depth=1", "model.dynamics.heads=2", "train.amp=none",
    ])
    return cfg


@pytest.fixture
def feats():
    torch.manual_seed(0)
    return torch.randn(2, 6, 32, 16)
