"""A tiny synthetic "feature world" for CPU tests and sanity checks.

Each patch's feature is the embedding of the front-most thing at that patch
(occluder > objects > background) plus Gaussian noise. A target object slides
horizontally behind a vertical occluder bar; distractors move and bounce.

Variants (rendered from the same random seed so they form matched pairs):
  possible       target passes behind the occluder and re-emerges
  vanish         target disappears while hidden and never re-emerges        (impossible)
  open_possible  no occluder; target keeps moving                            (possible)
  open_vanish    no occluder; target disappears in plain view               (impossible)
  probe_present  target slides behind the occluder and stays there           (belief probe)
  probe_absent   no target at all; every frame after the hiding moment is identical to
                 probe_present, so decoding "present vs absent" later requires memory

This is not a substitute for Kubric/IntPhys 2 - it only exercises the full
pipeline end-to-end and checks that the filter behaves as designed.
"""
from __future__ import annotations

import os

import numpy as np

from .manifest import write_manifest

VARIANTS = ("possible", "vanish", "open_possible", "open_vanish", "probe_present", "probe_absent")


def make_clip(seed: int, variant: str = "possible", T: int = 24, grid: tuple[int, int] = (8, 16),
              D: int = 32, n_distractors: int = 1, tau_steps: int | None = None, noise: float = 0.1,
              speed: float = 0.5, size: int = 2) -> dict:
    if variant not in VARIANTS:
        raise ValueError(variant)
    rng = np.random.default_rng(seed)
    H, W = grid
    n_obj = 1 + n_distractors
    emb_bg = rng.normal(0, 1, D)
    emb_occ = rng.normal(0, 1, D)
    emb_obj = rng.normal(0, 1, (n_obj, D)) * 1.5

    tau = int(tau_steps) if tau_steps is not None else int(rng.integers(2, 9))
    occ_w = size + int(round(tau * speed))
    occ_w = min(occ_w, W - 2 * size - 2)
    c0 = int(rng.integers(size + 1, W - occ_w - 1 + 1))
    has_occluder = not variant.startswith("open")

    # Target trajectory: start left of the occluder so that it is hidden around the middle.
    row = int(rng.integers(0, H - size + 1))
    t_enter = max(1, T // 2 - tau // 2 - int((size) / speed))
    x0 = c0 - speed * t_enter
    xs = x0 + speed * np.arange(T)

    # Distractors: random walk with bounce, kept away from the target row band when possible.
    d_pos = np.stack([rng.uniform(0, H - size, n_distractors), rng.uniform(0, W - size, n_distractors)], 1)
    d_vel = rng.uniform(-0.6, 0.6, (n_distractors, 2))

    feats = np.zeros((T, H, W, D), np.float32)
    seg = np.zeros((T, H, W), np.int64)
    full_area = np.zeros((T, n_obj))
    vis_area = np.zeros((T, n_obj))
    pos = np.zeros((T, n_obj, 2), np.float32)
    removed_from = None
    hidden_steps: list[int] = []

    for t in range(T):
        canvas = np.tile(emb_bg, (H, W, 1))
        lab = np.zeros((H, W), np.int64)
        # distractors
        for i in range(n_distractors):
            if t > 0:
                d_pos[i] += d_vel[i]
                for ax, lim in ((0, H - size), (1, W - size)):
                    if d_pos[i, ax] < 0 or d_pos[i, ax] > lim:
                        d_vel[i, ax] *= -1
                        d_pos[i, ax] = np.clip(d_pos[i, ax], 0, lim)
            r, c = int(round(d_pos[i, 0])), int(round(d_pos[i, 1]))
            canvas[r:r + size, c:c + size] = emb_obj[1 + i]
            lab[r:r + size, c:c + size] = 2 + i
            full_area[t, 1 + i] = size * size
            pos[t, 1 + i] = ((r + size / 2) / H, (c + size / 2) / W)
        # target
        x = xs[t]
        if variant == "probe_present" and removed_from is not None:
            x = xs[removed_from]          # stays (hidden) behind the occluder
        c = int(np.floor(x))
        present = variant != "probe_absent"
        if variant in ("vanish", "open_vanish") and removed_from is not None:
            present = False
        cells = [(rr, cc) for rr in range(row, row + size) for cc in range(c, c + size) if 0 <= cc < W]
        pos[t, 0] = ((row + size / 2) / H, (x + size / 2) / W)
        full_area[t, 0] = len(cells) if present else 0
        if present:
            for rr, cc in cells:
                canvas[rr, cc] = emb_obj[0]
                lab[rr, cc] = 1
        # occluder in front
        if has_occluder:
            canvas[:, c0:c0 + occ_w] = emb_occ
            lab[:, c0:c0 + occ_w] = 0
        for o in range(n_obj):
            vis_area[t, o] = (lab == o + 1).sum()
        # "would be hidden": all target cells inside the occluder columns (independent of presence)
        would_hide = bool(cells) and all(c0 <= cc < c0 + occ_w for _, cc in cells)
        if would_hide and has_occluder:
            hidden_steps.append(t)
        # decide removal / stopping moment (middle of the hidden interval; matched time in open variants)
        if removed_from is None:
            mid_t = t_enter + max(1, tau // 2)
            if variant in ("vanish", "probe_present") and would_hide and t >= mid_t - 1:
                removed_from = t + 1
            if variant == "open_vanish" and t >= mid_t:
                removed_from = t + 1
        feats[t] = canvas + rng.normal(0, noise, canvas.shape)
        seg[t] = lab

    # actual occlusion length on the uninterrupted trajectory (same for every variant of a seed)
    tau_actual = 0
    if has_occluder or variant.startswith("open"):
        for t in range(T):
            cc0 = int(np.floor(xs[t]))
            if all(c0 <= cc < c0 + occ_w for cc in range(cc0, cc0 + size)):
                tau_actual += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        ref = np.maximum(full_area.max(0, keepdims=True), 1)
        vis = vis_area / ref
    return {
        "features": feats.reshape(T, H * W, D).astype(np.float16),
        "seg_patch": seg.reshape(T, H * W).astype(np.uint8),
        "vis": vis.astype(np.float32),
        "pos": pos,
        "meta": {
            "variant": variant, "is_possible": variant in ("possible", "open_possible"),
            "tau_steps": tau_actual, "occluder": has_occluder, "seed": seed,
            "removed_from": removed_from, "hidden_steps": hidden_steps, "target_obj": 0,
            "hide_step": hidden_steps[0] if hidden_steps else None,
        },
    }


def write_synthetic_split(out_dir: str, n: int, variants: tuple[str, ...], seed0: int = 0,
                          paired: bool = False, **kw) -> str:
    """Writes <out_dir>/manifest.jsonl + feats/*.npy + labels/*.npz. Returns manifest path."""
    os.makedirs(os.path.join(out_dir, "feats"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)
    recs = []
    rng = np.random.default_rng(seed0)
    for i in range(n):
        seed = seed0 * 100003 + i
        vs = variants if paired else (variants[int(rng.integers(len(variants)))],)
        for v in vs:
            clip = make_clip(seed, v, **kw)
            cid = f"syn_{seed}_{v}"
            fpath = os.path.join(out_dir, "feats", cid + ".npy")
            lpath = os.path.join(out_dir, "labels", cid + ".npz")
            np.save(fpath, clip["features"])
            np.savez_compressed(lpath, vis=clip["vis"], seg_patch=clip["seg_patch"], pos=clip["pos"])
            T, N, D = clip["features"].shape
            meta = dict(clip["meta"])
            meta["pair_id"] = f"syn_{seed}"
            recs.append({"id": cid, "features": fpath, "labels": lpath, "T": T, "dim": D,
                         "grid": list(kw.get("grid", (8, 16))), "fps": 8, "meta": meta})
    path = os.path.join(out_dir, "manifest.jsonl")
    write_manifest(path, recs)
    return path
