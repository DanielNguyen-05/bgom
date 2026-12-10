"""Frozen encoders that turn a video into features [T_steps, N, D].

* VJEPA2Encoder  facebook/vjepa2-vitl-fpc64-256 (HF transformers >= 4.53). Clips of 16 frames,
                 tubelet 2 -> 8 steps x 16x16 patches x 1024. Long videos are processed in
                 consecutive non-overlapping 16-frame windows and concatenated in time.
* DINOv2Encoder  per-frame facebook/dinov2-base at 224 px (patch 14 -> 16x16 patches, 768 dims);
                 two consecutive frames are averaged so that one step = 2 frames, like V-JEPA.

Preprocessing is done here (not with the HF processor) so we control the resize policy:
  resize="squash"  resize the full frame to SxS (keeps everything in view; default)
  resize="crop"    shortest side -> S * 292/256, then centre crop (= HF V-JEPA 2 processor)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess(frames: np.ndarray, size: int, resize: str = "squash") -> torch.Tensor:
    """uint8 [T, H, W, 3] -> float [T, 3, size, size], ImageNet-normalised."""
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    if resize == "squash":
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    elif resize == "crop":
        short = int(round(size * 292 / 256))
        H, W = x.shape[-2:]
        scale = short / min(H, W)
        x = F.interpolate(x, size=(max(size, round(H * scale)), max(size, round(W * scale))),
                          mode="bilinear", antialias=True, align_corners=False)
        H, W = x.shape[-2:]
        top, left = (H - size) // 2, (W - size) // 2
        x = x[..., top:top + size, left:left + size]
    else:
        raise ValueError(resize)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def _pad_to_multiple(x: torch.Tensor, m: int) -> tuple[torch.Tensor, int]:
    T = x.shape[0]
    pad = (-T) % m
    if pad:
        x = torch.cat([x, x[-1:].expand(pad, *x.shape[1:])], 0)
    return x, pad


class VJEPA2Encoder:
    def __init__(self, model_id: str = "facebook/vjepa2-vitl-fpc64-256", device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16, clip_frames: int = 16, resize: str = "squash",
                 batch_windows: int = 8):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype, attn_implementation="sdpa")
        self.model.eval().to(device)
        cfg = self.model.config
        self.size = int(cfg.crop_size)
        self.patch = int(cfg.patch_size)
        self.tubelet = int(cfg.tubelet_size)
        self.grid = (self.size // self.patch, self.size // self.patch)
        self.dim = int(cfg.hidden_size)
        self.clip_frames = clip_frames
        self.device = device
        self.dtype = dtype
        self.resize = resize
        self.batch_windows = batch_windows

    @torch.no_grad()
    def __call__(self, frames: np.ndarray) -> np.ndarray:
        x = preprocess(frames, self.size, self.resize)                 # [T, 3, S, S]
        T0 = x.shape[0]
        x, _ = _pad_to_multiple(x, self.clip_frames)
        windows = x.view(-1, self.clip_frames, *x.shape[1:])            # [W, 16, 3, S, S]
        outs = []
        for i in range(0, windows.shape[0], self.batch_windows):
            batch = windows[i:i + self.batch_windows].to(self.device, self.dtype)
            h = self.model.get_vision_features(pixel_values_videos=batch)   # [b, 8*256, D]
            steps = self.clip_frames // self.tubelet
            outs.append(h.view(batch.shape[0], steps, -1, self.dim).float().cpu())
        feats = torch.cat(outs, 0).flatten(0, 1)                         # [W*8, N, D]
        n_steps = int(np.ceil(T0 / self.tubelet))
        return feats[:n_steps].numpy().astype(np.float16)


class DINOv2Encoder:
    def __init__(self, model_id: str = "facebook/dinov2-base", device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16, size: int = 224, resize: str = "squash",
                 batch_frames: int = 64, tubelet: int = 2):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).eval().to(device)
        self.size = size
        self.patch = int(self.model.config.patch_size)
        self.grid = (size // self.patch, size // self.patch)
        self.dim = int(self.model.config.hidden_size)
        self.device, self.dtype, self.resize = device, dtype, resize
        self.batch_frames = batch_frames
        self.tubelet = tubelet
        self.n_prefix = 1 + int(getattr(self.model.config, "num_register_tokens", 0) or 0)

    @torch.no_grad()
    def __call__(self, frames: np.ndarray) -> np.ndarray:
        x = preprocess(frames, self.size, self.resize)
        x, _ = _pad_to_multiple(x, self.tubelet)
        outs = []
        for i in range(0, x.shape[0], self.batch_frames):
            h = self.model(pixel_values=x[i:i + self.batch_frames].to(self.device, self.dtype)).last_hidden_state
            outs.append(h[:, self.n_prefix:].float().cpu())
        feats = torch.cat(outs, 0)                                       # [T, N, D]
        feats = feats.view(-1, self.tubelet, *feats.shape[1:]).mean(1)   # [T/2, N, D]
        n_steps = int(np.ceil(frames.shape[0] / self.tubelet))
        return feats[:n_steps].numpy().astype(np.float16)


def build_encoder(name: str, device: str = "cuda", resize: str = "squash", **kw):
    name = name.lower()
    if name in ("vjepa2", "vjepa2-vitl"):
        return VJEPA2Encoder(kw.pop("model_id", "facebook/vjepa2-vitl-fpc64-256"), device=device, resize=resize, **kw)
    if name in ("vjepa2-vith",):
        return VJEPA2Encoder("facebook/vjepa2-vith-fpc64-256", device=device, resize=resize, **kw)
    if name in ("dinov2", "dinov2-base"):
        return DINOv2Encoder(kw.pop("model_id", "facebook/dinov2-base"), device=device, resize=resize, **kw)
    raise ValueError(f"unknown encoder {name}")


def spatial_pool(feats: np.ndarray, grid: tuple[int, int], factor: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Average-pool features [T, N, D] on the patch grid by `factor` (disk-saving option)."""
    if factor <= 1:
        return feats, grid
    T, N, D = feats.shape
    x = torch.from_numpy(feats.astype(np.float32)).view(T, grid[0], grid[1], D).permute(0, 3, 1, 2)
    x = F.avg_pool2d(x, factor)
    g = (x.shape[-2], x.shape[-1])
    return x.permute(0, 2, 3, 1).reshape(T, -1, D).numpy().astype(np.float16), g
