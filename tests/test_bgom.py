import math

import pytest
import torch

from bgom.eval.surprise import step_surprise, video_surprise
from bgom.models.bgom import BGOM, build_bgom


def test_forward_shapes(tiny_cfg, feats):
    m = build_bgom(tiny_cfg)
    out = m(feats)
    B, T, N, _ = feats.shape
    K, d = 4, 16
    assert out["mu_bar"].shape == (B, T - 1, K, d)
    assert out["A"].shape == (B, T - 1, K, N)
    assert out["c"].shape == (B, T - 1, K)
    assert out["gate"].shape == (B, T - 1, K)
    assert torch.allclose(out["A"].sum(2), torch.ones(B, T - 1, N), atol=1e-5)   # softmax over slots
    assert torch.allclose(out["logpi"].exp().sum(-1), torch.ones(B, T - 1, K), atol=1e-5)
    mus, logSs = m.rollout(out["mu"][:, :2], out["logS"][:, :2], 3)
    assert mus.shape == (3, B, 2, K, d)
    assert (logSs[1:] >= logSs[:-1] - 1e-6).all(), "open-loop variance must not shrink"


def _set_const_R(model: BGOM, value: float):
    with torch.no_grad():
        model.g_R.last.weight.zero_()
        model.g_R.last.bias.fill_(value)


def test_kalman_gate_matches_closed_form(tiny_cfg, feats):
    m = build_bgom(tiny_cfg)
    _set_const_R(m, -1.0)
    out = m(feats)
    S_bar, R = out["logS_bar"].exp(), out["logR"].exp()
    assert torch.allclose(out["Kg"], S_bar / (S_bar + R), atol=1e-5)
    assert torch.allclose(out["logS"].exp(), (1 - out["Kg"]) * S_bar, rtol=1e-4, atol=1e-7)
    expected_mu = out["mu_bar"] + out["Kg"] * (out["o"] - out["mu_bar"])
    assert torch.allclose(out["mu"], expected_mu, atol=1e-5)


def test_gate_closes_and_variance_grows_when_R_is_huge(tiny_cfg, feats):
    m = build_bgom(tiny_cfg)
    _set_const_R(m, 8.0)                       # "fully occluded": observation carries no information
    out = m(feats)
    assert out["gate"].max() < 0.01
    logS = out["logS"].mean(dim=(0, 2, 3))     # per time step
    assert (logS[1:] > logS[:-1]).all(), "Sigma must grow every step while the gate is closed"


def _logR_grad_wrt_current_values(model, feats):
    k, v = model.encode(feats)
    init = model.init_state(k[:, 0].detach(), v[:, 0].detach())
    v1 = v[:, 1].detach().requires_grad_(True)
    out = model.step(init["mu"].detach(), init["logS"].detach(), k[:, 1].detach(), v1, init["bg"])
    out["logR"].sum().backward()
    return v1.grad


def test_R_does_not_see_prediction_error(tiny_cfg, feats):
    """Within one step, the values only enter o, so d logR / d v_t must be exactly zero unless the
    prediction error is an input of g_R (ablation 2). (R_t may depend on o_{t-1} through the
    belief history - that is allowed; it may not depend on the current innovation o_t - mu_bar_t.)"""
    g = _logR_grad_wrt_current_values(build_bgom(tiny_cfg), feats)
    assert g is None or g.abs().max() == 0
    tiny_cfg.model.r_inputs = ["c", "m", "logS", "err"]
    g = _logR_grad_wrt_current_values(build_bgom(tiny_cfg), feats)
    assert g is not None and g.abs().max() > 0


def test_occlusion_evidence_formula():
    # 2 slots + background (slot 0), 3 patches.
    A = torch.tensor([[[0.8, 0.1, 0.0],      # bg
                       [0.1, 0.1, 0.9],      # obj 1
                       [0.1, 0.8, 0.1]]])    # obj 2 (occluder) covers patch 1
    pi = torch.tensor([[[1 / 3] * 3, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    bg = torch.tensor([[1.0, 0.0, 0.0]])
    c = BGOM.occlusion_evidence(A, (pi + 1e-12).log(), bg)
    # obj 1 expects to be at patch 1, which belongs to obj 2 (0.8) -> c = 0.8
    assert math.isclose(c[0, 1].item(), 0.8, abs_tol=1e-5)
    # obj 2 expects patch 2, which belongs to obj 1 (0.9)
    assert math.isclose(c[0, 2].item(), 0.9, abs_tol=1e-5)


@pytest.mark.parametrize("gate", ["kalman", "sigmoid", "none"])
@pytest.mark.parametrize("q_mode", ["learned", "const", "zero"])
def test_variants_run_and_backprop(tiny_cfg, feats, gate, q_mode):
    tiny_cfg.model.gate = gate
    tiny_cfg.model.q_mode = q_mode
    m = build_bgom(tiny_cfg)
    out = m(feats)
    loss = out["mu_bar"].pow(2).mean() + out["logR"].mean()
    loss.backward()
    for kind in ("nll", "nll_nosigma", "l1"):
        s = video_surprise(out, kind)
        assert s.shape == (2,) and torch.isfinite(s).all()


def test_patch_memory(tiny_cfg, feats):
    tiny_cfg.model.memory_unit = "patch"
    tiny_cfg.model.patch_regions = [2, 4]
    m = build_bgom(tiny_cfg)
    out = m(feats)
    assert out["mu"].shape[2] == 8
    assert torch.allclose(out["c"], torch.zeros_like(out["c"]))


def test_surprise_prefers_bigger_error(tiny_cfg, feats):
    m = build_bgom(tiny_cfg)
    out = m(feats)
    out2 = dict(out)
    out2["o"] = out["o"] + 3.0
    assert (step_surprise(out2) > step_surprise(out)).all()
