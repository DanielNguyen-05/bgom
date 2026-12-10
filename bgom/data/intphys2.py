"""IntPhys 2 metadata + pairing.

Main/metadata.csv and Debug/metadata.csv columns (HF dataset facebook/IntPhys2):
  SceneIndex, name, file_name, game_name, condition, env, type, occluder, Difficulty, Camera
`type` is one of 1_Possible, 1_Impossible, 2_Possible, 2_Impossible; the four videos of a
scene share SceneIndex. Held-Out has no public metadata (submit answers to the leaderboard).

Two pairwise protocols are reported:
  * matched  : (v_Possible, v_Impossible) for v in {1, 2}           -> 2 pairs / scene
  * scene    : every possible vs every impossible video in the scene -> 4 pairs / scene
A pair is correct when surprise(impossible) > surprise(possible).
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class IntPhys2Video:
    name: str
    file_name: str
    scene: str
    variant: str          # "1" / "2"
    possible: bool
    condition: str
    difficulty: str
    game_name: str = ""
    camera: str = ""
    occluder: str = ""


def _get(row: dict, *keys: str, default: str = "") -> str:
    lower = {k.lower(): v for k, v in row.items()}
    for k in keys:
        if k.lower() in lower and lower[k.lower()] is not None:
            return str(lower[k.lower()])
    return default


def read_metadata(csv_path: str) -> list[IntPhys2Video]:
    vids = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            typ = _get(row, "type")
            if "_" in typ:
                variant, label = typ.split("_", 1)
            else:
                variant, label = "1", typ
            vids.append(IntPhys2Video(
                name=_get(row, "name"),
                file_name=_get(row, "file_name"),
                scene=_get(row, "SceneIndex"),
                variant=variant,
                possible=label.lower().startswith("possible"),
                condition=_get(row, "condition", default="unknown"),
                difficulty=_get(row, "Difficulty", default="unknown"),
                game_name=_get(row, "game_name"),
                camera=_get(row, "Camera"),
                occluder=_get(row, "occluder"),
            ))
    return vids


def video_list_for_extraction(root: str, split: str = "Main") -> list[dict]:
    """Records for `bgom extract` (id = video name, path = absolute mp4 path)."""
    vids = read_metadata(os.path.join(root, split, "metadata.csv"))
    out = []
    for v in vids:
        out.append({"id": v.name, "path": os.path.join(root, split, v.file_name),
                    "meta": {"scene": v.scene, "variant": v.variant, "is_possible": v.possible,
                             "condition": v.condition, "difficulty": v.difficulty,
                             "game_name": v.game_name, "camera": v.camera, "split": split}})
    return out


def make_pairs(vids: list[IntPhys2Video], protocol: str = "matched") -> list[tuple[IntPhys2Video, IntPhys2Video]]:
    """Returns (possible, impossible) pairs."""
    by_scene: dict[str, list[IntPhys2Video]] = defaultdict(list)
    for v in vids:
        by_scene[v.scene].append(v)
    pairs = []
    for scene, vs in by_scene.items():
        pos = [v for v in vs if v.possible]
        imp = [v for v in vs if not v.possible]
        if protocol == "matched":
            for p in pos:
                for i in imp:
                    if p.variant == i.variant:
                        pairs.append((p, i))
        elif protocol == "scene":
            pairs += [(p, i) for p in pos for i in imp]
        else:
            raise ValueError(protocol)
    return pairs


def pairwise_accuracy(scores: dict[str, float], pairs, ties: str = "half") -> dict:
    """Overall + per-condition + per-difficulty + condition x difficulty accuracy."""
    buckets: dict[str, list[float]] = defaultdict(list)
    missing = 0
    for p, i in pairs:
        if p.name not in scores or i.name not in scores:
            missing += 1
            continue
        sp, si = scores[p.name], scores[i.name]
        if si > sp:
            r = 1.0
        elif si == sp:
            r = 0.5 if ties == "half" else 0.0
        else:
            r = 0.0
        for key in ("all", f"cond/{p.condition}", f"diff/{p.difficulty}",
                    f"cond_diff/{p.condition}/{p.difficulty}"):
            buckets[key].append(r)
    res = {k: {"acc": float(sum(v) / len(v)), "n": len(v)} for k, v in sorted(buckets.items())}
    res["missing_pairs"] = missing
    return res
