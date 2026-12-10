"""Baseline: surprise from the *original* V-JEPA 2 predictor (no memory).

Protocol (following the V-JEPA intuitive-physics evaluations):
  * sliding windows of `window` frames (default 16) with stride `stride` frames;
  * the encoder sees only the first `context` frames of a window (default 8), the predictor
    predicts the tokens of the remaining frames;
  * targets are the encoder features of the full window at those positions;
  * window surprise = mean L1 between layer-normed prediction and target;
  * video surprise = max (or mean) over windows.
This reproduces the kind of number the proposal quotes as baseline (57.5% on IntPhys 2 is the
published V-JEPA 2 figure; re-measure it with this script before comparing).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..features.encoders import preprocess


class VJEPA2PredictorSurprise:
    def __init__(self, model_id: str = "facebook/vjepa2-vitl-fpc64-256", device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16, window: int = 16, context: int = 8, stride: int = 2,
                 resize: str = "squash", batch: int = 8):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype, attn_implementation="sdpa").eval().to(device)
        cfg = self.model.config
        self.size, self.tubelet = int(cfg.crop_size), int(cfg.tubelet_size)
        self.n_sp = (self.size // int(cfg.patch_size)) ** 2
        assert window % self.tubelet == 0 and context % self.tubelet == 0 and context < window
        self.window, self.context, self.stride = window, context, stride
        self.device, self.dtype, self.resize, self.batch = device, dtype, resize, batch

    @torch.no_grad()
    def window_surprise(self, clips: torch.Tensor) -> torch.Tensor:
        """clips [B, window, 3, S, S] -> [B]"""
        B = clips.shape[0]
        n_ctx = (self.context // self.tubelet) * self.n_sp
        n_all = (self.window // self.tubelet) * self.n_sp
        ctx = self.model.get_vision_features(pixel_values_videos=clips[:, : self.context])       # [B, n_ctx, D]
        full = self.model.get_vision_features(pixel_values_videos=clips)                        # [B, n_all, D]
        cm = [torch.arange(n_ctx, device=clips.device).unsqueeze(0).repeat(B, 1)]
        tm = [torch.arange(n_ctx, n_all, device=clips.device).unsqueeze(0).repeat(B, 1)]
        pred = self.model.predictor(encoder_hidden_states=ctx, context_mask=cm, target_mask=tm).last_hidden_state
        tgt = full[:, n_ctx:]
        pred = F.layer_norm(pred.float(), pred.shape[-1:])
        tgt = F.layer_norm(tgt.float(), tgt.shape[-1:])
        return (pred - tgt).abs().mean(dim=(1, 2))

    @torch.no_grad()
    def __call__(self, frames: np.ndarray) -> dict:
        x = preprocess(frames, self.size, self.resize)
        if x.shape[0] < self.window:
            x = torch.cat([x, x[-1:].expand(self.window - x.shape[0], *x.shape[1:])], 0)
        starts = list(range(0, x.shape[0] - self.window + 1, self.stride))
        scores = []
        for i in range(0, len(starts), self.batch):
            clips = torch.stack([x[s:s + self.window] for s in starts[i:i + self.batch]]).to(self.device, self.dtype)
            scores.append(self.window_surprise(clips).cpu())
        s = torch.cat(scores).numpy()
        return {"max": float(s.max()), "mean": float(s.mean()), "trace": s.tolist(), "starts": starts}


def run_baseline(videos: list[dict], out: str, device: str, fps: float = 8.0, source_fps: float | None = None,
                 window: int = 16, context: int = 8, stride: int = 2, resize: str = "squash",
                 intphys2_metadata: str | None = None) -> dict:
    """Score every video with the V-JEPA 2 predictor and report pair accuracy.

    intphys2_metadata: path to an IntPhys 2 metadata.csv (IntPhys 2 pairing); otherwise pairs come from
    meta.pair_id / meta.is_possible (Kubric, synthetic)."""
    import json
    import os

    from ..features.video_io import read_video

    scorer = VJEPA2PredictorSurprise(device=device, window=window, context=context, stride=stride, resize=resize)
    os.makedirs(out, exist_ok=True)
    scores: dict[str, dict[str, float]] = {"max": {}, "mean": {}}
    for i, v in enumerate(videos):
        frames, _ = read_video(v["path"], fps or None, source_fps)
        r = scorer(frames)
        scores["max"][v["id"]] = r["max"]
        scores["mean"][v["id"]] = r["mean"]
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(videos)}", flush=True)
    with open(os.path.join(out, "scores.json"), "w") as f:
        json.dump(scores, f)
    if intphys2_metadata:
        from ..data.intphys2 import make_pairs, pairwise_accuracy, read_metadata
        vids = read_metadata(intphys2_metadata)
        rep = {agg: {proto: pairwise_accuracy(scores[agg], make_pairs(vids, proto)) for proto in ("matched", "scene")}
               for agg in scores}
        summary = {agg: rep[agg]["matched"]["all"] for agg in rep}
    else:
        from .voe import pair_accuracy_from_meta
        recs = [{"id": v["id"], "meta": v.get("meta", {})} for v in videos]
        rep = {agg: pair_accuracy_from_meta(recs, scores[agg]) for agg in scores}
        summary = {agg: rep[agg].get("all") for agg in rep}
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(summary, indent=2))
    return rep
