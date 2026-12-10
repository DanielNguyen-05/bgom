"""Stage-2 losses (block-design doc, section 'Hàm loss'):

  L = L_filt + lambda_h L_roll + lambda_o L_occ + lambda_pi L_pi + lambda_f L_floor (+ lambda_v L_vis)

All NLLs are averaged over the belief dim d so loss magnitudes do not scale with d.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..models.layers import gaussian_nll


def _slot_mask(out: dict, skip_bg: bool) -> torch.Tensor:
    """[B, 1, K] float mask of slots that enter the loss."""
    bg = out["bg"]
    if not skip_bg:
        return torch.ones_like(bg).unsqueeze(1)
    return (1.0 - bg).unsqueeze(1)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.expand_as(x)
    return (x * mask).sum() / mask.sum().clamp(min=1.0)


def filt_loss(out: dict, stopgrad_target: bool = True, skip_bg: bool = False) -> torch.Tensor:
    """One-step NLL of o_t under N(mu_bar_t, Sigma_bar_t + R_t). out tensors are [B, T', K, d]."""
    target = out["o"].detach() if stopgrad_target else out["o"]
    nll = gaussian_nll(target, out["mu_bar"], out["logV"]).mean(-1)       # [B, T', K]
    return _masked_mean(nll, _slot_mask(out, skip_bg))


def roll_loss(model, out: dict, horizon: int, skip_bg: bool = False) -> torch.Tensor:
    """Open-loop NLL: from the filtered belief at step t, predict h = 1..H steps ahead with no
    observations and score the (stop-gradient) closed-loop observation o_{t+h}."""
    Tp = out["mu"].shape[1]
    horizon = int(min(horizon, Tp - 1))
    if horizon < 1:
        return out["mu"].new_zeros(())
    mu0 = out["mu"][:, : Tp - 1]            # filtered state after step t (t = 1..T'-1)
    logS0 = out["logS"][:, : Tp - 1]
    mus, logSs = model.rollout(mu0, logS0, horizon)                     # [H, B, T'-1, K, d]
    target = out["o"].detach()
    logR = out["logR"]
    mask = _slot_mask(out, skip_bg)
    total, count = 0.0, 0
    for h in range(1, horizon + 1):
        n = Tp - h                           # number of valid starting points for this h
        mu_h = mus[h - 1][:, :n]
        logV = torch.logaddexp(logSs[h - 1][:, :n], logR[:, h:h + n])
        nll = gaussian_nll(target[:, h:h + n], mu_h, logV).mean(-1)      # [B, n, K]
        total = total + _masked_mean(nll, mask)
        count += 1
    return total / count


def occ_loss(out: dict, events: list[tuple[int, int, int]], reappear_steps: int = 2) -> torch.Tensor:
    """NLL of the target slot at the reappearance steps after an (artificial or real) occlusion.

    events: list of (batch_index, slot_index, reappear_step) where reappear_step indexes the
    stacked outputs (i.e. original time t - 1)."""
    if not events:
        return out["o"].new_zeros(())
    Tp = out["o"].shape[1]
    vals = []
    for b, k, tr in events:
        for dt in range(reappear_steps):
            t = tr + dt
            if 0 <= t < Tp:
                nll = gaussian_nll(out["o"][b, t, k].detach(), out["mu_bar"][b, t, k],
                                   out["logV"][b, t, k]).mean()
                vals.append(nll)
    if not vals:
        return out["o"].new_zeros(())
    return torch.stack(vals).mean()


def footprint_loss(out: dict) -> torch.Tensor:
    """CE(pi_t, sg(A_t normalised over patches)) weighted by sg(gate): learn where the object
    is only while it is visible."""
    A = out["A"].detach()
    target = A / A.sum(-1, keepdim=True).clamp(min=1e-6)
    ce = -(target * out["logpi"]).sum(-1)                                  # [B, T', K]
    w = out["gate"].detach() * (1.0 - out["bg"]).unsqueeze(1)
    return (ce * w).sum() / w.sum().clamp(min=1e-6)


def floor_loss(out: dict, floor: float) -> torch.Tensor:
    pen = F.relu(floor - out["logR"]).pow(2).mean()
    if "logQ" in out:
        pen = pen + F.relu(floor - out["logQ"]).pow(2).mean()
    return pen


def vis_loss(out: dict, vis_target: torch.Tensor | None, vis_mask: torch.Tensor | None) -> torch.Tensor:
    """BCE(gate, visibility) on known entries (ablation 6). vis_*: [B, T', K]."""
    if vis_target is None or vis_mask is None or vis_mask.sum() == 0:
        return out["gate"].new_zeros(())
    g = out["gate"].clamp(1e-5, 1 - 1e-5)
    bce = F.binary_cross_entropy(g, vis_target.to(g.dtype), reduction="none")
    return (bce * vis_mask).sum() / vis_mask.sum()


def roll_horizon(step: int, cfg_loss: Any) -> int:
    hmax = int(cfg_loss.get("roll_max_h", 4))
    ramp = int(cfg_loss.get("roll_curriculum_steps", 0))
    if ramp <= 0:
        return hmax
    return max(1, min(hmax, 1 + int((hmax - 1) * step / ramp)))


def total_loss(model, out: dict, cfg_loss: Any, step: int, events=None,
               vis_target=None, vis_mask=None, reappear_steps: int = 2) -> tuple[torch.Tensor, dict]:
    skip_bg = bool(cfg_loss.get("skip_bg_in_loss", False))
    terms: dict[str, torch.Tensor] = {}
    terms["filt"] = filt_loss(out, bool(cfg_loss.get("stopgrad_target", True)), skip_bg)
    if cfg_loss.lambda_roll > 0:
        terms["roll"] = roll_loss(model, out, roll_horizon(step, cfg_loss), skip_bg)
    if cfg_loss.lambda_occ > 0:
        terms["occ"] = occ_loss(out, events or [], reappear_steps)
    if cfg_loss.lambda_pi > 0 and model.memory_unit == "slot":
        terms["pi"] = footprint_loss(out)
    if cfg_loss.lambda_floor > 0:
        terms["floor"] = floor_loss(out, float(cfg_loss.floor_logvar))
    if cfg_loss.get("lambda_vis", 0) > 0:
        terms["vis"] = vis_loss(out, vis_target, vis_mask)
    weights = {"filt": cfg_loss.lambda_filt, "roll": cfg_loss.lambda_roll, "occ": cfg_loss.lambda_occ,
               "pi": cfg_loss.lambda_pi, "floor": cfg_loss.lambda_floor, "vis": cfg_loss.get("lambda_vis", 0)}
    loss = sum(float(weights[k]) * v for k, v in terms.items())
    stats = {f"loss/{k}": v.detach() for k, v in terms.items()}
    stats["loss/total"] = loss.detach()
    return loss, stats
