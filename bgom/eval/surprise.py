"""Surprise scores (ablation 3) and video-level aggregation.

  nll          0.5 * sum_d [ (o - mu_bar)^2 / (Sigma_bar + R) + log(Sigma_bar + R) ]   (BGOM)
  nll_nosigma  same with variance = R only (ignores the belief uncertainty Sigma_bar)
  l1           mean_d |o - mu_bar|   (what V-JEPA style VoE evaluations use)

S_video = reduce_t sum_k S_{t,k}   (reduce = max by default), skipping the first steps and,
optionally, the background slot.
"""
from __future__ import annotations

import torch


def step_surprise(out: dict, kind: str = "nll") -> torch.Tensor:
    """-> [B, T', K]."""
    o, mu_bar = out["o"].float(), out["mu_bar"].float()
    if kind == "nll":
        logV = out["logV"].float()
    elif kind == "nll_nosigma":
        logV = out["logR"].float()
    elif kind == "l1":
        return (o - mu_bar).abs().mean(-1)
    else:
        raise ValueError(kind)
    return 0.5 * ((o - mu_bar) ** 2 * torch.exp(-logV) + logV).sum(-1)


def video_surprise(out: dict, kind: str = "nll", exclude_bg: bool = True, reduce_time: str = "max",
                   skip_first: int = 1) -> torch.Tensor:
    s = step_surprise(out, kind)                                   # [B, T', K]
    if exclude_bg:
        s = s * (1.0 - out["bg"]).unsqueeze(1)
    per_t = s.sum(-1)                                              # [B, T']
    if skip_first > 0 and per_t.shape[1] > skip_first:
        per_t = per_t[:, skip_first:]
    if reduce_time == "max":
        return per_t.amax(dim=1)
    if reduce_time == "mean":
        return per_t.mean(dim=1)
    raise ValueError(reduce_time)


def surprise_trace(out: dict, kind: str = "nll", exclude_bg: bool = True) -> torch.Tensor:
    s = step_surprise(out, kind)
    if exclude_bg:
        s = s * (1.0 - out["bg"]).unsqueeze(1)
    return s.sum(-1)
