"""Belief probe ("how long is a hidden object remembered?").

Probe clips come in pairs that differ only *before* the hiding moment:
  probe_present  the target slides behind the occluder and stays there
  probe_absent   no target at all
After `meta.hide_step` every frame of the two worlds is identical, so a probe that still
tells them apart at step hide_step + dt can only do so from memory.

For each dt we train a logistic-regression probe (group k-fold over pairs) on a
permutation-invariant summary of the model state and report accuracy. The memory duration
is the largest dt such that accuracy >= threshold for every dt' <= dt.

Representations:
  bgom      [ sum_k (1-bg_k) pi_k  (spatial 'object expected here' map, N),
              mean_k mu, max_k mu, mean_k log Sigma ]  over non-background slots
  encoder   mean-pooled encoder features at that step (memoryless reference -> ~chance)
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..data.manifest import load_features, read_manifest
from .metrics import cv_logreg_accuracy
from .voe import run_video


def bgom_state(out: dict, i: int) -> np.ndarray:
    fg = 1.0 - out["bg"][0].numpy()                                # [K]
    pi = np.exp(out["logpi"][0, i].numpy())                         # [K, N]
    heat = (fg[:, None] * pi).sum(0)
    mu = out["mu"][0, i].numpy()[fg > 0.5]
    logS = out["logS"][0, i].numpy()[fg > 0.5]
    return np.concatenate([heat, mu.mean(0), mu.max(0), logS.mean(0)])


def run_probe(model, manifest: str, device: str, max_dt: int = 40, threshold: float = 0.75,
              reps=("bgom", "encoder"), step_seconds: float = 0.25) -> dict:
    recs = [r for r in read_manifest(manifest)
            if r.get("meta", {}).get("variant") in ("probe_present", "probe_absent")]
    by_pair = defaultdict(dict)
    for r in recs:
        by_pair[r["meta"]["pair_id"]][r["meta"]["variant"]] = r
    data = {rep: defaultdict(lambda: ([], [], [])) for rep in reps}
    for pid, pair in by_pair.items():
        if len(pair) != 2:
            continue
        hide = pair["probe_present"]["meta"].get("hide_step")
        if hide is None:
            continue
        for variant, rec in pair.items():
            feats = load_features(rec["features"])
            out = run_video(model, feats, device) if "bgom" in reps else None
            T = feats.shape[0]
            for dt in range(0, max_dt + 1):
                t = int(hide) + dt
                if t >= T:
                    break
                y = 1 if variant == "probe_present" else 0
                if "bgom" in reps and t >= 1:
                    X, Y, G = data["bgom"][dt]
                    X.append(bgom_state(out, t - 1)); Y.append(y); G.append(pid)
                if "encoder" in reps:
                    X, Y, G = data["encoder"][dt]
                    X.append(feats[t].astype(np.float32).mean(0)); Y.append(y); G.append(pid)
    report: dict = {}
    for rep in reps:
        curve = {}
        for dt, (X, Y, G) in sorted(data[rep].items()):
            if len(set(G)) < 4:
                continue
            curve[dt] = cv_logreg_accuracy(np.stack(X), np.array(Y), np.array(G))
        dur = -1
        for dt in sorted(curve):
            if curve[dt] >= threshold:
                dur = dt
            else:
                break
        report[rep] = {"accuracy_vs_dt": curve, "memory_steps": dur,
                       "memory_seconds": (dur + 1) * step_seconds if dur >= 0 else 0.0}
    return report
