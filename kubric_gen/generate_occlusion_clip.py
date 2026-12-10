"""Render one controlled-occlusion clip with Kubric (run INSIDE the Kubric docker image).

    docker run --rm -v "$PWD:/work" -w /work kubricdockerhub/kubruntu \
        python3 kubric_gen/generate_occlusion_clip.py --seed 7 --variant possible \
        --tau 2.0 --out data/kubric/test/s000007_possible

Scene: fixed camera; a target object slides left->right on a line behind a static occluder
wall, so it is hidden for `tau` seconds; 0-2 distractors move elsewhere. All variants of a
seed share every random choice, so they form matched pairs:

  possible       target re-emerges                              (training + VoE "possible")
  vanish         target removed while hidden, never re-emerges  (VoE "impossible")
  open_possible  same motion, no occluder                       (possible)
  open_vanish    no occluder; target disappears in plain view   (impossible; tests that R only
                                                                  rises with occlusion evidence)
  probe_present  target slides behind the wall and stops there  (belief probe)
  probe_absent   no target at all                               (belief probe)

Outputs rgba_XXXXX.png, segmentation_XXXXX.png and events.json (fps, object ids, projected 2-D
positions of every object in every frame - also when hidden - and the clip meta data).

NOTE: written against the public Kubric API (kb.Scene, kb.Sphere/kb.Cube,
kb.PrincipledBSDFMaterial, Blender renderer, kb.write_image_dict, kb.adjust_segmentation_idxs).
It has not been executed in this repository's CI; run one clip and look at it before
launching thousands.
"""
import argparse
import json
import os

import numpy as np

VARIANTS = ("possible", "vanish", "open_possible", "open_vanish", "probe_present", "probe_absent")
CAM_POS = np.array([0.0, -10.0, 3.0])
CAM_LOOK = np.array([0.0, 0.0, 0.75])
FOCAL, SENSOR = 35.0, 32.0
Y_OCC, Y_TGT = 0.0, 1.5


def project(p):
    """Pinhole projection of world point p -> (row, col) in [0, 1] (square image)."""
    fwd = CAM_LOOK - CAM_POS
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    d = np.asarray(p) - CAM_POS
    z = d @ fwd
    u = 0.5 + (FOCAL / SENSOR) * (d @ right) / z
    v = 0.5 - (FOCAL / SENSOR) * (d @ up) / z
    return float(v), float(u)


def plan(seed, tau, fps, n_frames):
    """All random choices of a seed (shared by the variants)."""
    rng = np.random.default_rng(seed)
    p = {"r": float(rng.uniform(0.3, 0.5)), "shape": str(rng.choice(["sphere", "cube"])),
         "occ_w": float(rng.uniform(1.5, 3.5)), "occ_h": 2.2, "occ_x": float(rng.uniform(-1.0, 1.0)),
         "hue_t": float(rng.uniform()), "hue_o": float(rng.uniform()), "hue_f": float(rng.uniform()),
         "n_distr": int(rng.integers(0, 3)), "t_hide": float(rng.uniform(1.5, 2.5))}
    scale = (Y_TGT - CAM_POS[1]) / (Y_OCC - CAM_POS[1])        # occluder footprint on the target plane
    span = p["occ_w"] * scale - 2 * p["r"]
    if tau is None:
        tau = float(rng.choice([0.5, 1, 2, 3, 4, 6, 8]))
    p["tau"] = tau
    p["v"] = span / tau
    x_hide = p["occ_x"] * scale - span / 2                      # target centre when it becomes hidden
    t = np.arange(n_frames) / fps
    p["x"] = (x_hide + p["v"] * (t - p["t_hide"])).tolist()
    p["mid_frame"] = int(round((p["t_hide"] + tau / 2) * fps))
    p["hide_frame"] = int(np.ceil(p["t_hide"] * fps))
    p["distr"] = [{"y": float(rng.uniform(2.5, 4.0)), "x0": float(rng.uniform(-4, 4)),
                   "vx": float(rng.uniform(-1, 1)), "r": float(rng.uniform(0.25, 0.4)),
                   "hue": float(rng.uniform())} for _ in range(p["n_distr"])]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--tau", type=float, default=None, help="seconds hidden (default: random)")
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=64, help="Cycles samples per pixel")
    a = ap.parse_args()

    import kubric as kb
    from kubric.renderer.blender import Blender

    p = plan(a.seed, a.tau, a.fps, a.frames)
    scene = kb.Scene(resolution=(a.res, a.res), frame_start=0, frame_end=a.frames - 1, frame_rate=a.fps)
    renderer = Blender(scene, samples_per_pixel=a.samples)
    scene += kb.Cube(name="floor", scale=(20, 20, 0.05), position=(0, 0, -0.05), static=True,
                     material=kb.PrincipledBSDFMaterial(color=kb.Color.from_hsv(p["hue_f"], 0.2, 0.6)))
    scene += kb.DirectionalLight(name="sun", position=(-2, -4, 6), look_at=(0, 0, 0), intensity=2.0)
    scene.ambient_illumination = kb.Color(0.15, 0.15, 0.15)
    scene.camera = kb.PerspectiveCamera(name="camera", position=tuple(CAM_POS), look_at=tuple(CAM_LOOK),
                                        focal_length=FOCAL, sensor_width=SENSOR)

    occluded = not a.variant.startswith("open")
    seg_assets, object_seg_ids = [], []
    target = None
    if a.variant != "probe_absent":
        mat = kb.PrincipledBSDFMaterial(color=kb.Color.from_hsv(p["hue_t"], 0.8, 0.9))
        if p["shape"] == "sphere":
            target = kb.Sphere(name="target", scale=p["r"], material=mat)
        else:
            target = kb.Cube(name="target", scale=p["r"], material=mat)
        scene += target
        seg_assets.append(target)
        object_seg_ids.append(len(seg_assets))
    if occluded:
        occ = kb.Cube(name="occluder", scale=(p["occ_w"] / 2, 0.05, p["occ_h"] / 2),
                      position=(p["occ_x"], Y_OCC, p["occ_h"] / 2), static=True,
                      material=kb.PrincipledBSDFMaterial(color=kb.Color.from_hsv(p["hue_o"], 0.5, 0.5)))
        scene += occ
        seg_assets.append(occ)          # not an "object" for the labels (maps to background)
    distr = []
    for i, d in enumerate(p["distr"]):
        o = kb.Sphere(name=f"distr{i}", scale=d["r"],
                      material=kb.PrincipledBSDFMaterial(color=kb.Color.from_hsv(d["hue"], 0.7, 0.8)))
        scene += o
        distr.append(o)
        seg_assets.append(o)
        object_seg_ids.append(len(seg_assets))

    gone = np.array([0.0, 0.0, -20.0])
    positions = []
    for f in range(a.frames):
        frame_pos = []
        if target is not None:
            x = p["x"][f]
            if a.variant == "probe_present" and f >= p["mid_frame"]:
                x = p["x"][p["mid_frame"]]
            pos = np.array([x, Y_TGT, p["r"]])
            removed = a.variant in ("vanish", "open_vanish") and f >= p["mid_frame"]
            target.position = tuple(gone if removed else pos)
            target.keyframe_insert("position", f)
            frame_pos.append(project(pos))
        for o, d in zip(distr, p["distr"]):
            x = d["x0"] + d["vx"] * f / a.fps
            x = (x + 5) % 10 - 5                      # wrap around
            pos = np.array([x, d["y"], d["r"]])
            o.position = tuple(pos)
            o.keyframe_insert("position", f)
            frame_pos.append(project(pos))
        positions.append(frame_pos)

    data = renderer.render(return_layers=("rgba", "segmentation"))
    data["segmentation"] = kb.adjust_segmentation_idxs(data["segmentation"], scene.assets, seg_assets)
    os.makedirs(a.out, exist_ok=True)
    kb.write_image_dict(data, a.out)

    pair_id = f"k{a.seed:06d}"
    meta = {"clip_id": f"{pair_id}_{a.variant}", "pair_id": pair_id, "seed": a.seed, "variant": a.variant,
            "is_possible": a.variant in ("possible", "open_possible"), "occluder": occluded,
            "tau_sec": p["tau"], "tau_steps": int(round(p["tau"] * a.fps / 2)),
            "hide_step": p["hide_frame"] // 2, "mid_step": p["mid_frame"] // 2, "fps": a.fps}
    with open(os.path.join(a.out, "events.json"), "w") as fh:
        json.dump({"fps": a.fps, "num_frames": a.frames, "object_seg_ids": object_seg_ids,
                   "positions_2d": positions, "meta": meta}, fh)
    kb.done()


if __name__ == "__main__":
    main()
