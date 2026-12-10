"""End-to-end smoke test on the synthetic feature world (CPU, ~1 minute)."""
import os

import torch

from bgom.config import load_config
from bgom.data.synthetic import write_synthetic_split
from bgom.eval.belief_probe import run_probe
from bgom.eval.occlusion_analysis import analyse
from bgom.training.stage2 import load_trained, train_bgom
from bgom.training.stage1 import train_stage1
from conftest import ROOT


def test_stage1_stage2_eval(tmp_path):
    kw = dict(T=12, grid=(4, 8), D=16)
    tr = write_synthetic_split(str(tmp_path / "train"), 16, ("possible", "open_possible"), seed0=1, **kw)
    va = write_synthetic_split(str(tmp_path / "val"), 4, ("possible", "vanish", "open_possible", "open_vanish"),
                               seed0=2, paired=True, **kw)
    pr = write_synthetic_split(str(tmp_path / "probe"), 6, ("probe_present", "probe_absent"), seed0=3,
                               paired=True, **kw)
    over = [f"data.train_manifest={tr}", f"data.val_manifest={va}", "data.seq_len=12", "data.window_stride=12",
            "data.num_workers=0", "data.batch_size=4", "data.feature_dim=16", "data.grid=[4,8]",
            "model.num_slots=3", "model.slot_dim=16", "model.footprint_dim=16", "model.head_hidden=32",
            "model.dynamics.width=32", "model.dynamics.depth=1", "model.dynamics.heads=2",
            "occlusion.min_steps=2", "occlusion.max_steps=4", "occlusion.min_obj_mass=1.0", "occlusion.prob=1.0",
            "train.max_steps=4", "train.log_every=2", "train.eval_every=4", "train.ckpt_every=4",
            "train.warmup_steps=1", "train.amp=none", "stage1.max_steps=4", "stage1.warmup_steps=1",
            "stage1.decoder_hidden=32", f"output_dir={tmp_path / 's1'}"]
    cfg = load_config(os.path.join(ROOT, "configs", "base.yaml"), over)
    s1 = train_stage1(cfg, "cpu")
    cfg2 = load_config(os.path.join(ROOT, "configs", "base.yaml"),
                       over + [f"model.stage1_ckpt={s1}", f"output_dir={tmp_path / 's2'}", "occlusion.source=both"])
    ck = train_bgom(cfg2, "cpu")
    model, cfg3 = load_trained(ck)
    # stage-1 reader really is frozen and loaded
    st = torch.load(s1, weights_only=False)["model"]
    assert torch.allclose(model.reader.to_k.weight, st["reader.to_k.weight"])
    rep = analyse(model, va, "cpu", cfg3)
    assert "voe" in rep and "gate_vs_hidden_steps" in rep
    probe = run_probe(model, pr, "cpu", max_dt=3)
    assert "bgom" in probe and "encoder" in probe
