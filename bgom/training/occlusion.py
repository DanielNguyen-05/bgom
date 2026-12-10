"""Artificial occlusion in feature space (for L_occ).

For a chosen object slot k* and a window [t0, t0 + tau), the patches covered by the
object (from a clean, no-grad filter pass) are replaced by patches of *another object*
(taken from a donor clip in the batch). Using real object features rather than an
empty/mask token matters: it makes the occlusion evidence c rise, so the model learns
"hidden behind something" and not "objects may silently vanish".

Also provides the real-occlusion event finder for Kubric clips with labels ("data" source).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..models.layers import dilate_mask_2d


@dataclass
class OcclusionEvent:
    batch: int
    slot: int
    t0: int          # first occluded time step (original indexing, t >= 1)
    tau: int         # number of occluded steps
    source: str = "feature"

    @property
    def reappear(self) -> int:
        return self.t0 + self.tau  # first visible step after the occlusion


def _object_masks(A: torch.Tensor, k: int) -> torch.Tensor:
    """A [T, K, N] -> bool [T, N]: patches where slot k wins the softmax."""
    return A.argmax(dim=1) == k


@torch.no_grad()
def apply_feature_occlusion(feats: torch.Tensor, A_clean: torch.Tensor, bg: torch.Tensor,
                            grid: tuple[int, int], cfg, generator: torch.Generator | None = None
                            ) -> tuple[torch.Tensor, list[OcclusionEvent], torch.Tensor, torch.Tensor]:
    """
    feats   [B, T, N, D]  clean features (not modified in place)
    A_clean [B, T, K, N]  attention of a clean pass at every original step (t=0 included)
    bg      [B, K]        background one-hot
    Returns (occluded feats, events, vis_target [B, T, K], vis_mask [B, T, K]).
    vis_* use original time indexing; vis_target=0 inside the window for k*, 1 for visible frames
    of k* before/after, vis_mask marks which entries are known.
    """
    B, T, N, D = feats.shape
    K = A_clean.shape[2]
    g = generator
    out = feats.clone()
    events: list[OcclusionEvent] = []
    vis_target = torch.zeros(B, T, K, device=feats.device)
    vis_mask = torch.zeros(B, T, K, device=feats.device)
    min_steps, max_steps = int(cfg.min_steps), int(cfg.max_steps)
    reappear = int(cfg.get("reappear_steps", 2))

    def rand(n: int) -> int:
        return int(torch.randint(n, (1,), generator=g).item())

    for b in range(B):
        if torch.rand((1,), generator=g).item() > float(cfg.prob):
            continue
        # Max tau such that t0 >= 2 and the reappearance window fits.
        tau_hi = min(max_steps, T - 2 - reappear)
        if tau_hi < min_steps:
            continue
        tau = min_steps + rand(tau_hi - min_steps + 1)
        t0 = 2 + rand(T - reappear - tau - 2 + 1)
        # Candidate object slots: non-background with enough mass over the window.
        mass = (A_clean[b, t0 - 1:t0 + tau + reappear].argmax(dim=1, keepdim=False)
                .unsqueeze(1) == torch.arange(K, device=feats.device).view(1, K, 1)).float().sum(-1)
        mean_mass = mass.mean(0)                                           # [K]
        mean_mass = mean_mass * (1.0 - bg[b])
        cands = torch.nonzero(mean_mass >= float(cfg.min_obj_mass)).flatten().tolist()
        if not cands:
            continue
        k = cands[rand(len(cands))]
        masks = _object_masks(A_clean[b, t0:t0 + tau], k)                  # [tau, N]
        masks = dilate_mask_2d(masks, grid, int(cfg.get("dilate", 1)))
        if bool(cfg.get("static_occluder", True)):
            masks = masks.any(dim=0, keepdim=True).expand(tau, -1)
        if masks.sum() == 0:
            continue
        # Donor patches: an object of another clip (or another object of this clip when B == 1).
        db = (b + 1 + rand(max(1, B - 1))) % B if B > 1 else b
        dA = A_clean[db, t0]
        dbg = bg[db]
        dmass = torch.stack([(dA.argmax(0) == j).sum() for j in range(K)]).float() * (1 - dbg)
        if db == b:
            dmass[k] = 0
        j = int(dmass.argmax().item())
        donor_idx = torch.nonzero(dA.argmax(0) == j).flatten()
        if donor_idx.numel() == 0:
            donor_idx = torch.arange(N, device=feats.device)
        # A fixed random donor patch per occluded location (consistent "occluder texture").
        pick = donor_idx[torch.randint(donor_idx.numel(), (N,), generator=g).to(donor_idx.device)]
        donor = feats[db, t0, pick]                                        # [N, D]
        for i in range(tau):
            m = masks[i]
            out[b, t0 + i, m] = donor[m]
        events.append(OcclusionEvent(b, k, t0, tau))
        vis_target[b, t0 - 1, k] = 1.0
        vis_mask[b, t0 - 1, k] = 1.0
        vis_mask[b, t0:t0 + tau, k] = 1.0
        vis_target[b, t0 + tau:t0 + tau + reappear, k] = 1.0
        vis_mask[b, t0 + tau:t0 + tau + reappear, k] = 1.0
    return out, events, vis_target, vis_mask


def find_data_occlusion_events(vis: np.ndarray, seg_patch: np.ndarray, A: np.ndarray, bg: np.ndarray,
                               min_steps: int, vis_thresh: float = 0.1, iou_thresh: float = 0.2
                               ) -> list[tuple[int, int, int, int]]:
    """Real occlusions in labelled clips (Kubric).

    vis       [T, O] visible fraction of each object (relative to its unoccluded size)
    seg_patch [T, N] object index per patch (0 = background, i+1 = object i)
    A         [T, K, N] slot attention
    Returns list of (object, slot, t_hidden_start, t_reappear) with original time indices.
    The object is matched to a slot by IoU at the last visible step before the occlusion.
    """
    T, O = vis.shape
    K = A.shape[1]
    events = []
    win = A.argmax(axis=1)                                     # [T, N]
    for o in range(O):
        hidden = vis[:, o] < vis_thresh
        t = 1
        while t < T:
            if hidden[t] and not hidden[t - 1]:
                start = t
                while t < T and hidden[t]:
                    t += 1
                if t < T and (t - start) >= min_steps:
                    tv = start - 1
                    gt = seg_patch[tv] == (o + 1)
                    best, best_iou = -1, 0.0
                    for k in range(K):
                        if bg[k] > 0.5:
                            continue
                        pm = win[tv] == k
                        inter = np.logical_and(gt, pm).sum()
                        union = np.logical_or(gt, pm).sum()
                        iou = inter / union if union else 0.0
                        if iou > best_iou:
                            best, best_iou = k, iou
                    if best >= 0 and best_iou >= iou_thresh:
                        events.append((o, best, start, t))
            else:
                t += 1
    return events
