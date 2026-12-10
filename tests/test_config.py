import glob
import os

from bgom.config import load_config
from conftest import ROOT


def test_overrides_and_attribute_access():
    cfg = load_config(os.path.join(ROOT, "configs", "base.yaml"), ["model.gate=sigmoid", "loss.lambda_occ=0"])
    assert cfg.model.gate == "sigmoid"
    assert cfg.loss.lambda_occ == 0
    assert cfg.model.dynamics.depth == 4


def test_every_ablation_config_loads_and_builds():
    from bgom.models.bgom import build_bgom
    for path in sorted(glob.glob(os.path.join(ROOT, "configs", "ablations", "*.yaml"))):
        cfg = load_config(path, ["model.dynamics.depth=1", "model.slot_dim=16", "model.dynamics.width=32",
                                 "model.footprint_dim=16", "model.head_hidden=32"])
        assert cfg.output_dir.startswith("runs/"), path
        build_bgom(cfg)
