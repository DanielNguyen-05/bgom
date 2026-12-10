import numpy as np
import torch

from bgom.training.occlusion import apply_feature_occlusion, find_data_occlusion_events
from bgom.training.losses import roll_horizon, total_loss
from bgom.models.bgom import build_bgom


def test_total_loss_backward(tiny_cfg, feats):
    m = build_bgom(tiny_cfg)
    out = m(feats)
    loss, stats = total_loss(m, out, tiny_cfg.loss, step=10, events=[(0, 1, 3)])
    assert torch.isfinite(loss)
    loss.backward()
    assert {"loss/filt", "loss/roll", "loss/occ", "loss/pi", "loss/floor"} <= set(stats)
    grads = [p.grad for p in m.dynamics.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)


def test_roll_curriculum(tiny_cfg):
    tiny_cfg.loss.roll_curriculum_steps = 100
    assert roll_horizon(0, tiny_cfg.loss) == 1
    assert roll_horizon(100, tiny_cfg.loss) == tiny_cfg.loss.roll_max_h


def test_feature_occlusion_only_touches_object_patches_in_window(tiny_cfg):
    B, T, N, D, K = 2, 12, 32, 16, 4
    torch.manual_seed(1)
    feats = torch.randn(B, T, N, D)
    A = torch.full((B, T, K, N), 0.01)
    A[:, :, 0] = 0.97                       # background everywhere...
    A[:, :, 0, 5:9] = 0.01
    A[:, :, 2, 5:9] = 0.97                  # ...except slot 2 owns patches 5..8
    A[:, :, 0, 20:24] = 0.01
    A[:, :, 3, 20:24] = 0.97                # slot 3 owns 20..23 (donor)
    bg = torch.zeros(B, K)
    bg[:, 0] = 1
    cfg = tiny_cfg.occlusion
    cfg.prob, cfg.min_steps, cfg.max_steps, cfg.min_obj_mass, cfg.dilate = 1.0, 2, 4, 2.0, 0
    g = torch.Generator().manual_seed(0)
    occ, events, vt, vm = apply_feature_occlusion(feats, A, bg, (4, 8), cfg, g)
    assert events
    for e in events:
        changed = (occ[e.batch] != feats[e.batch]).any(-1)          # [T, N]
        rows = changed.any(-1).nonzero().flatten().tolist()
        assert rows == list(range(e.t0, e.t0 + e.tau))
        assert changed[:, :5].sum() == 0 and changed[:, 9:].sum() == 0
        assert vm[e.batch, e.t0:e.t0 + e.tau, e.slot].all() and vt[e.batch, e.t0:e.t0 + e.tau, e.slot].sum() == 0


def test_data_occlusion_events_match_slot():
    T, N, K = 10, 8, 3
    vis = np.ones((T, 1))
    vis[3:7, 0] = 0.0
    seg = np.zeros((T, N), int)
    seg[:, 2:4] = 1
    A = np.full((T, K, N), 0.1)
    A[:, 0] = 0.8
    A[:, 1, 2:4] = 0.9
    A[:, 0, 2:4] = 0.05
    events = find_data_occlusion_events(vis, seg, A, np.array([1, 0, 0]), min_steps=2)
    assert events == [(0, 1, 3, 7)]
