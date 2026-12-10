"""Controlled-occlusion analysis on labelled clips (Kubric or synthetic):

  * VoE pair accuracy as a function of occlusion length tau           (main figure, panel a)
  * mean belief variance Sigma of the occluded object vs time hidden   (panel b; should grow)
  * gate g of the occluded object vs time hidden                       (panel c; should go to ~0)
  * gate-vs-visibility AUROC (labels used for measurement only)
  * footprint calibration at reappearance (credible-region hit rate, ECE)
  * position probe: ridge from the object's belief mean to its 2-D position, trained on visible
    steps, evaluated on hidden steps vs time hidden
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..data.manifest import load_labels
from .metrics import (auroc, calibration_from_hits, credible_region_hits, fit_ridge, predict_ridge)
from .voe import pair_accuracy_from_meta, score_manifest

VIS_T = 0.1


def match_objects_to_slots(A_full: np.ndarray, seg_patch: np.ndarray, vis: np.ndarray, bg: np.ndarray,
                           iou_min: float = 0.2) -> dict[int, int]:
    """Object -> slot by IoU at the object's most visible early step (before any long occlusion)."""
    T, K, N = A_full.shape
    win = A_full.argmax(1)
    out = {}
    for o in range(vis.shape[1]):
        if vis[:, o].max() < 0.5:
            continue
        hidden = np.nonzero(vis[:, o] < VIS_T)[0]
        first_hidden = hidden[0] if len(hidden) else T
        cand = range(0, max(1, first_hidden))
        t_ref = max(cand, key=lambda t: vis[t, o])
        gt = seg_patch[t_ref] == o + 1
        best, best_iou = -1, 0.0
        for k in range(K):
            if bg[k] > 0.5:
                continue
            pm = win[t_ref] == k
            union = np.logical_or(gt, pm).sum()
            iou = np.logical_and(gt, pm).sum() / union if union else 0.0
            if iou > best_iou:
                best, best_iou = k, iou
        if best >= 0 and best_iou >= iou_min:
            out[o] = best
    return out


def _time_since_hidden(vis_o: np.ndarray) -> np.ndarray:
    """-1 while visible, otherwise number of steps since the object became hidden."""
    out = np.full(len(vis_o), -1)
    run = -1
    for t, v in enumerate(vis_o):
        if v < VIS_T:
            run = run + 1 if run >= 0 else 0
            out[t] = run
        else:
            run = -1
    return out


def analyse(model, manifest: str, device: str, cfg, max_videos: int | None = None,
            levels: np.ndarray = np.linspace(0.1, 0.9, 9)) -> dict:
    res = score_manifest(model, manifest, device, kinds=("nll", "nll_nosigma", "l1"),
                         exclude_bg=bool(cfg.surprise.exclude_bg), reduce_time=cfg.surprise.reduce_time,
                         skip_first=int(cfg.surprise.skip_first), max_videos=max_videos, keep_traces=True)
    report: dict = {"voe": {k: pair_accuracy_from_meta(res["records"], s) for k, s in res["scores"].items()}}

    sigma_by_dt: dict[int, list] = defaultdict(list)
    gate_by_dt: dict[int, list] = defaultdict(list)
    gate_scores, gate_labels = [], []
    hits = []
    probe_X, probe_Y, probe_dt, probe_vid = [], [], [], []
    for vi, rec in enumerate(res["records"]):
        if not rec.get("labels"):
            continue
        meta = rec.get("meta", {})
        if meta.get("is_possible") is False:
            continue      # dynamics of impossible clips are not "ground truth" for these curves
        lab = load_labels(rec["labels"])
        if "vis" not in lab or "seg_patch" not in lab:
            continue
        tr = res["traces"][rec["id"]]
        A_full = np.concatenate([tr["init_A"][None], tr["A"]], 0)          # [T, K, N]
        T = A_full.shape[0]
        vis, seg = lab["vis"][:T], lab["seg_patch"][:T]
        match = match_objects_to_slots(A_full, seg, vis, tr["bg"])
        for o, k in match.items():
            dts = _time_since_hidden(vis[:, o])
            for t in range(1, T):
                i = t - 1                                                    # index into traces
                g = float(tr["gate"][i, k])
                gate_scores.append(1.0 - g)
                gate_labels.append(int(dts[t] >= 0))
                if dts[t] >= 0:
                    sigma_by_dt[int(dts[t])].append(float(tr["logS_bar"][i, k]))
                    gate_by_dt[int(dts[t])].append(g)
                # reappearance: hidden at t-1 (>= 2 steps), visible at t -> calibration of prior footprint
                if t >= 2 and dts[t] < 0 and dts[t - 1] >= 1:
                    cells = np.nonzero(seg[t] == o + 1)[0]
                    if len(cells):
                        gh, gw = model.grid
                        rr, cc = cells // gw, cells % gw
                        centre = int(round(rr.mean())) * gw + int(round(cc.mean()))
                        hits.append(credible_region_hits(tr["logpi"][i, k], centre, levels))
                if "pos" in lab:
                    probe_X.append(np.concatenate([tr["mu"][i, k], tr["logS"][i, k]]))
                    probe_Y.append(lab["pos"][t, o])
                    probe_dt.append(int(dts[t]))
                    probe_vid.append(vi)

    report["sigma_vs_hidden_steps"] = {dt: float(np.mean(v)) for dt, v in sorted(sigma_by_dt.items())}
    report["gate_vs_hidden_steps"] = {dt: float(np.mean(v)) for dt, v in sorted(gate_by_dt.items())}
    report["gate_visibility_auroc"] = auroc(np.array(gate_scores), np.array(gate_labels)) if gate_scores else float("nan")
    report["calibration"] = calibration_from_hits(np.array(hits), levels) if hits else {"n": 0}

    if probe_X:
        X, Y = np.stack(probe_X), np.stack(probe_Y)
        dt, vid = np.array(probe_dt), np.array(probe_vid)
        test_vid = vid % 5 == 0
        train = (~test_vid) & (dt < 0)
        if train.sum() > X.shape[1]:
            m = fit_ridge(X[train], Y[train])
            err = np.linalg.norm(predict_ridge(m, X) - Y, axis=-1)
            rep = {"visible": float(err[test_vid & (dt < 0)].mean()) if (test_vid & (dt < 0)).any() else None}
            for d in sorted(set(dt[test_vid & (dt >= 0)].tolist())):
                rep[f"hidden_{d:02d}"] = float(err[test_vid & (dt == d)].mean())
            report["position_probe_err"] = rep
    return report
