"""Run a trained BGOM over every video of a manifest and compute VoE scores.

Generic pair accuracy for manifests whose records carry meta.pair_id and meta.is_possible
(synthetic and Kubric data). IntPhys 2 has its own pairing in eval/intphys2.py.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

from ..data.manifest import read_manifest, load_features
from .surprise import surprise_trace, video_surprise

KEEP = ("o", "mu_bar", "logV", "logR", "logS_bar", "gate", "c", "A", "logpi", "mu", "logS")


@torch.no_grad()
def run_video(model, feats: np.ndarray | torch.Tensor, device: str, chunk: int | None = None,
              keep: tuple[str, ...] = KEEP) -> dict:
    """Filter one whole video [T, N, D]. Returns per-step outputs on CPU (batch dim kept, B=1)."""
    x = torch.as_tensor(np.array(feats, dtype=np.float32)).unsqueeze(0).to(device)
    out = model(x, keep=keep)
    res = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in out.items() if k != "init"}
    res["init"] = {k: v.cpu() for k, v in out["init"].items()}
    return res


@torch.no_grad()
def score_manifest(model, manifest: str, device: str, kinds: tuple[str, ...] = ("nll", "nll_nosigma", "l1"),
                   exclude_bg: bool = True, reduce_time: str = "max", skip_first: int = 1,
                   max_videos: int | None = None, keep_traces: bool = False) -> dict[str, Any]:
    model.eval()
    recs = read_manifest(manifest)
    if max_videos:
        recs = recs[:max_videos]
    scores: dict[str, dict[str, float]] = {k: {} for k in kinds}
    traces: dict[str, dict] = {}
    for rec in recs:
        out = run_video(model, load_features(rec["features"]), device)
        for kind in kinds:
            s = video_surprise(out, kind, exclude_bg, reduce_time, skip_first)
            scores[kind][rec["id"]] = float(s[0])
        if keep_traces:
            traces[rec["id"]] = {
                "surprise": surprise_trace(out, "nll", exclude_bg)[0].numpy(),
                "gate": out["gate"][0].numpy(), "c": out["c"][0].numpy(),
                "logS_bar": out["logS_bar"][0].mean(-1).numpy(), "bg": out["bg"][0].numpy(),
                "A": out["A"][0].numpy(), "logpi": out["logpi"][0].numpy(),
                "mu": out["mu"][0].numpy(), "logS": out["logS"][0].numpy(),
                "init_A": out["init"]["A"][0].numpy(),
            }
    return {"records": recs, "scores": scores, "traces": traces}


def pair_accuracy_from_meta(records: list[dict], scores: dict[str, float],
                            group_key: str | None = "family") -> dict:
    """Pairs every impossible clip with the possible clip(s) of the same meta.pair_id.

    group_key='family' splits results into 'occluded' (variant without 'open') and 'open'.
    Also reports accuracy per tau (meta.tau_steps) when available."""
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        m = r.get("meta", {})
        if "pair_id" in m and "is_possible" in m:
            by_pair[m["pair_id"]].append(r)
    buckets: dict[str, list[float]] = defaultdict(list)
    for pid, rs in by_pair.items():
        for imp in [r for r in rs if not r["meta"]["is_possible"]]:
            fam_i = "open" if str(imp["meta"].get("variant", "")).startswith("open") else "occluded"
            for pos in [r for r in rs if r["meta"]["is_possible"]]:
                fam_p = "open" if str(pos["meta"].get("variant", "")).startswith("open") else "occluded"
                if group_key == "family" and fam_p != fam_i:
                    continue
                if imp["id"] not in scores or pos["id"] not in scores:
                    continue
                si, sp = scores[imp["id"]], scores[pos["id"]]
                r = 1.0 if si > sp else (0.5 if si == sp else 0.0)
                buckets["all"].append(r)
                buckets[f"family/{fam_i}"].append(r)
                tau = imp["meta"].get("tau_steps")
                if tau is not None:
                    buckets[f"tau/{fam_i}/{int(tau):02d}"].append(r)
    return {k: {"acc": float(np.mean(v)), "n": len(v)} for k, v in sorted(buckets.items())}
