"""Convert a rendered Kubric clip (see kubric_gen/generate_occlusion_clip.py) into step-level labels.

Expected clip directory:
  rgba_00000.png ...            RGB(A) frames
  segmentation_00000.png ...    instance ids (0 = background), uint8/uint16 PNG
  events.json                   written by the generator: fps, object list, projected 2-D
                                positions per frame, variant, occlusion interval, ...

Labels are aligned with V-JEPA tubelets: step t covers frames (2t, 2t+1); labels use frame 2t+1.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np


def _read_png(path: str) -> np.ndarray:
    try:
        import imageio.v3 as iio
        return np.asarray(iio.imread(path))
    except ImportError:
        from PIL import Image
        return np.asarray(Image.open(path))


def seg_to_patches(seg: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Majority instance id per patch after squashing the frame onto the grid. seg [H, W] -> [N]."""
    H, W = seg.shape[:2]
    gh, gw = grid
    ys = (np.arange(gh + 1) * H / gh).astype(int)
    xs = (np.arange(gw + 1) * W / gw).astype(int)
    out = np.zeros((gh, gw), np.int64)
    for i in range(gh):
        for j in range(gw):
            block = seg[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].ravel()
            if block.size:
                vals, counts = np.unique(block, return_counts=True)
                # An object wins the patch if it covers >= 30% of it (small objects still show up).
                obj = vals[vals > 0]
                if obj.size:
                    c_obj = counts[vals > 0]
                    best = int(obj[c_obj.argmax()])
                    if c_obj.max() >= 0.3 * block.size:
                        out[i, j] = best
                        continue
                out[i, j] = int(vals[counts.argmax()])
    return out.reshape(-1)


def labels_from_clip_dir(clip_dir: str, grid: tuple[int, int] = (16, 16), tubelet: int = 2,
                         object_ids: list[int] | None = None) -> dict[str, np.ndarray]:
    seg_files = sorted(glob.glob(os.path.join(clip_dir, "segmentation_*.png")))
    if not seg_files:
        raise FileNotFoundError(f"no segmentation_*.png in {clip_dir}")
    events = {}
    ev_path = os.path.join(clip_dir, "events.json")
    if os.path.exists(ev_path):
        with open(ev_path) as f:
            events = json.load(f)
    segs = np.stack([_read_png(p).astype(np.int64) for p in seg_files])
    if segs.ndim == 4:
        segs = segs[..., 0]
    if object_ids is None:
        object_ids = events.get("object_seg_ids") or sorted(int(i) for i in np.unique(segs) if i > 0)
    F_ = segs.shape[0]
    T = F_ // tubelet
    counts = np.stack([(segs == oid).reshape(F_, -1).sum(1) for oid in object_ids], 1).astype(np.float32)
    ref = np.maximum(counts.max(0, keepdims=True), 1.0)
    vis_f = counts / ref
    frame_idx = np.arange(T) * tubelet + (tubelet - 1)
    vis = vis_f[frame_idx]
    remap = {oid: i + 1 for i, oid in enumerate(object_ids)}
    seg_patch = np.zeros((T, grid[0] * grid[1]), np.uint8)
    for t, fi in enumerate(frame_idx):
        sp = seg_to_patches(segs[fi], grid)
        seg_patch[t] = np.vectorize(lambda x: remap.get(int(x), 0))(sp)
    out = {"vis": vis.astype(np.float32), "seg_patch": seg_patch}
    if "positions_2d" in events:   # [F, O, 2] normalised (row, col), defined even when hidden
        p = np.asarray(events["positions_2d"], np.float32)
        out["pos"] = p[frame_idx]
    return out
