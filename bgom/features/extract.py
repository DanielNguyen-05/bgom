"""Extract frozen-encoder features to disk (run once per dataset, on a GPU node).

Input: a JSONL video list, one record per line: {"id": ..., "path": video.mp4 | frame_dir, "meta": {...}}
       (make one with `bgom make-video-list`), or an IntPhys 2 root + split.
Output: <out>/feats/<id>.npy (float16 [T_steps, N, D]), optional <out>/labels/<id>.npz,
        <out>/manifest.jsonl (or manifest.part<k>.jsonl when sharded; merge with `--merge`).
"""
from __future__ import annotations

import glob
import json
import os
import time

import numpy as np

from ..data.manifest import read_manifest, write_manifest


def load_video_list(videos: str | None = None, intphys2_root: str | None = None, split: str = "Main") -> list[dict]:
    if intphys2_root:
        if split.lower().startswith("held"):
            vids = sorted(glob.glob(os.path.join(intphys2_root, split, "**", "*.mp4"), recursive=True))
            return [{"id": os.path.splitext(os.path.basename(v))[0], "path": v, "meta": {"split": split}}
                    for v in vids]
        from ..data.intphys2 import video_list_for_extraction
        return video_list_for_extraction(intphys2_root, split)
    if not videos:
        raise SystemExit("give --videos or --intphys2-root")
    with open(videos) as f:
        return [json.loads(line) for line in f if line.strip()]


def merge_parts(out_dir: str) -> None:
    parts = sorted(glob.glob(os.path.join(out_dir, "manifest.part*.jsonl")))
    recs, seen = [], set()
    for p in parts:
        for r in read_manifest(p):
            if r["id"] not in seen:
                seen.add(r["id"])
                recs.append(r)
    write_manifest(os.path.join(out_dir, "manifest.jsonl"), recs)
    print(f"merged {len(parts)} parts -> {len(recs)} records")


def extract(videos: list[dict], out: str, encoder: str = "vjepa2", device: str = "cuda", fps: float = 8.0,
            source_fps: float | None = None, resize: str = "squash", pool: int = 1, max_frames: int = 0,
            kubric_labels: bool = False, shard: int = 0, num_shards: int = 1, skip_existing: bool = False) -> None:
    from ..data.kubric_labels import labels_from_clip_dir
    from .encoders import build_encoder, spatial_pool
    from .video_io import read_video

    if kubric_labels and fps and source_fps and fps != source_fps:
        raise SystemExit("--kubric-labels needs frames at the extraction fps: render Kubric at --fps "
                         "(e.g. 8) and pass the same --source-fps, so labels and features stay aligned")
    videos = videos[shard::num_shards]
    os.makedirs(os.path.join(out, "feats"), exist_ok=True)
    if kubric_labels:
        os.makedirs(os.path.join(out, "labels"), exist_ok=True)
    enc = build_encoder(encoder, device=device, resize=resize)
    part = os.path.join(out, "manifest.jsonl" if num_shards == 1 else f"manifest.part{shard}.jsonl")
    existing = {r["id"]: r for r in read_manifest(part)} if os.path.exists(part) else {}
    records = list(existing.values())
    t_start = time.time()
    for i, v in enumerate(videos):
        vid = str(v["id"])
        fpath = os.path.join(out, "feats", f"{vid}.npy")
        if skip_existing and vid in existing and os.path.exists(fpath):
            continue
        try:
            frames, vfps = read_video(v["path"], fps or None, source_fps)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {vid}: {e}", flush=True)
            continue
        if max_frames:
            frames = frames[:max_frames]
        feats = enc(frames)
        feats, grid = spatial_pool(feats, enc.grid, pool)
        np.save(fpath, feats)
        rec = {"id": vid, "features": fpath, "T": int(feats.shape[0]), "grid": list(grid),
               "dim": int(feats.shape[-1]), "fps": float(vfps), "encoder": encoder,
               "resize": resize, "meta": v.get("meta", {})}
        if kubric_labels:
            labels = labels_from_clip_dir(v.get("label_dir", v["path"]), grid=tuple(grid))
            T = feats.shape[0]
            labels = {k: a[:T] for k, a in labels.items()}
            lpath = os.path.join(out, "labels", f"{vid}.npz")
            np.savez_compressed(lpath, **labels)
            rec["labels"] = lpath
        existing[vid] = rec
        records = list(existing.values())
        if (i + 1) % 20 == 0 or i + 1 == len(videos):
            write_manifest(part, records)
            el = time.time() - t_start
            print(f"{i + 1}/{len(videos)} videos, {el / (i + 1):.2f}s/video", flush=True)
    write_manifest(part, records)
