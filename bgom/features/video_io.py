"""Video decoding with graceful fallbacks: torchcodec -> decord -> PyAV -> image folder (the cluster env installs only PyAV).

All readers return uint8 frames [T, H, W, 3] sampled at `target_fps` (None = native fps).
"""
from __future__ import annotations

import glob
import os

import numpy as np


def _sample_indices(n_frames: int, native_fps: float, target_fps: float | None) -> np.ndarray:
    if not target_fps or not native_fps or target_fps >= native_fps:
        return np.arange(n_frames)
    step = native_fps / target_fps
    return np.unique(np.floor(np.arange(0, n_frames, step)).astype(int).clip(0, n_frames - 1))


def read_image_folder(path: str, pattern: str = "rgba_*.png") -> np.ndarray:
    files = sorted(glob.glob(os.path.join(path, pattern)))
    if not files:
        files = sorted(glob.glob(os.path.join(path, "*.png")) + glob.glob(os.path.join(path, "*.jpg")))
    if not files:
        raise FileNotFoundError(f"no frames found in {path}")
    try:
        import imageio.v3 as iio
        frames = [np.asarray(iio.imread(f)) for f in files]
    except ImportError:
        from PIL import Image
        frames = [np.asarray(Image.open(f)) for f in files]
    arr = np.stack(frames)
    if arr.ndim == 3:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    return arr[..., :3].astype(np.uint8)


def read_video(path: str, target_fps: float | None = None, source_fps: float | None = None
               ) -> tuple[np.ndarray, float]:
    """Returns (frames [T, H, W, 3] uint8, fps of the returned frames)."""
    if os.path.isdir(path):
        frames = read_image_folder(path)
        fps = source_fps or 24.0
        idx = _sample_indices(len(frames), fps, target_fps)
        return frames[idx], (target_fps or fps)

    errors = []
    try:
        from torchcodec.decoders import VideoDecoder
        dec = VideoDecoder(path)
        n = dec.metadata.num_frames
        fps = float(dec.metadata.average_fps)
        idx = _sample_indices(n, fps, target_fps)
        frames = dec.get_frames_at(indices=idx.tolist()).data  # [T, C, H, W]
        return frames.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8), (target_fps or fps)
    except Exception as e:  # noqa: BLE001
        errors.append(f"torchcodec: {e}")
    try:
        import decord
        vr = decord.VideoReader(path)
        fps = float(vr.get_avg_fps())
        idx = _sample_indices(len(vr), fps, target_fps)
        return vr.get_batch(idx.tolist()).asnumpy().astype(np.uint8), (target_fps or fps)
    except Exception as e:  # noqa: BLE001
        errors.append(f"decord: {e}")
    try:
        import av
        with av.open(path) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 30.0
            frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        arr = np.stack(frames)
        idx = _sample_indices(len(arr), fps, target_fps)
        return arr[idx], (target_fps or fps)
    except Exception as e:  # noqa: BLE001
        errors.append(f"pyav: {e}")
    raise RuntimeError(f"could not decode {path}: " + " | ".join(errors))
