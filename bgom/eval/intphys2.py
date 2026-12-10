"""IntPhys 2 evaluation: pairwise accuracy by principle (condition) x difficulty, plus a
leaderboard-style JSONL (model_answer = 1 if judged possible) for the Held-Out split."""
from __future__ import annotations

import json
import os

import numpy as np

from ..data.intphys2 import make_pairs, pairwise_accuracy, read_metadata
from .voe import score_manifest


def threshold_from_scores(scores: dict[str, float], possible: dict[str, bool]) -> float:
    """Threshold maximising balanced accuracy of 'surprise > thr => impossible'."""
    names = [n for n in scores if n in possible]
    if not names:
        return float(np.median(list(scores.values())))
    s = np.array([scores[n] for n in names])
    y = np.array([not possible[n] for n in names])   # 1 = impossible
    best, best_t = -1.0, float(np.median(s))
    for t in np.unique(s):
        pred = s > t
        tpr = (pred & y).sum() / max(1, y.sum())
        tnr = (~pred & ~y).sum() / max(1, (~y).sum())
        if (tpr + tnr) / 2 > best:
            best, best_t = (tpr + tnr) / 2, float(t)
    return best_t


def evaluate_intphys2(model, manifest: str, metadata_csv: str, device: str, cfg, out_dir: str,
                      kinds=("nll", "nll_nosigma", "l1"), heldout_manifest: str | None = None,
                      calib_metadata_csv: str | None = None, calib_manifest: str | None = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    vids = read_metadata(metadata_csv)
    res = score_manifest(model, manifest, device, kinds=kinds, exclude_bg=bool(cfg.surprise.exclude_bg),
                         reduce_time=cfg.surprise.reduce_time, skip_first=int(cfg.surprise.skip_first))
    report: dict = {}
    for kind in kinds:
        report[kind] = {proto: pairwise_accuracy(res["scores"][kind], make_pairs(vids, proto))
                        for proto in ("matched", "scene")}
    with open(os.path.join(out_dir, "intphys2_scores.json"), "w") as f:
        json.dump(res["scores"], f)
    with open(os.path.join(out_dir, "intphys2_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # Held-Out: absolute decisions need a threshold, calibrated on Debug (or Main if no Debug given).
    if heldout_manifest:
        kind = cfg.surprise.kind
        if calib_metadata_csv and calib_manifest:
            cal_vids = read_metadata(calib_metadata_csv)
            cal = score_manifest(model, calib_manifest, device, kinds=(kind,),
                                 exclude_bg=bool(cfg.surprise.exclude_bg), reduce_time=cfg.surprise.reduce_time,
                                 skip_first=int(cfg.surprise.skip_first))["scores"][kind]
        else:
            cal_vids, cal = vids, res["scores"][kind]
        thr = threshold_from_scores(cal, {v.name: v.possible for v in cal_vids})
        ho = score_manifest(model, heldout_manifest, device, kinds=(kind,),
                            exclude_bg=bool(cfg.surprise.exclude_bg), reduce_time=cfg.surprise.reduce_time,
                            skip_first=int(cfg.surprise.skip_first))["scores"][kind]
        path = os.path.join(out_dir, "heldout_answers.jsonl")
        with open(path, "w") as f:
            for name, s in sorted(ho.items()):
                f.write(json.dumps({"name": name, "model_answer": int(s <= thr), "surprise": s}) + "\n")
        report["heldout"] = {"threshold": thr, "n": len(ho), "answers": path}
    return report


def format_table(report: dict, kind: str = "nll", proto: str = "matched") -> str:
    r = report[kind][proto]
    conds = sorted({k.split("/")[1] for k in r if k.startswith("cond_diff/")})
    diffs = sorted({k.split("/")[2] for k in r if k.startswith("cond_diff/")})
    lines = ["| condition | " + " | ".join(diffs) + " | all |", "|---" * (len(diffs) + 2) + "|"]
    for c in conds:
        cells = [f"{100 * r[f'cond_diff/{c}/{d}']['acc']:.1f}" if f"cond_diff/{c}/{d}" in r else "-" for d in diffs]
        lines.append(f"| {c} | " + " | ".join(cells) + f" | {100 * r[f'cond/{c}']['acc']:.1f} |")
    cells = [f"{100 * r[f'diff/{d}']['acc']:.1f}" for d in diffs]
    lines.append("| all | " + " | ".join(cells) + f" | {100 * r['all']['acc']:.1f} |")
    return "\n".join(lines)
