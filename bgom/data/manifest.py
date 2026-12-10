"""Datasets over pre-extracted features.

Manifest format (one JSON object per line, written by `bgom extract`, see bgom/features/extract.py)::

    {"id": "clip_000123",
     "features": "feats/clip_000123.npy",     # float16 [T, N, D], path relative to manifest dir
     "T": 48, "grid": [16, 16], "dim": 1024, "fps": 8,
     "labels": "labels/clip_000123.npz",      # optional: vis [T,O], seg_patch [T,N], pos [T,O,2]
     "meta": {...}}                           # free-form (pair ids, variant, tau, ...)
"""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


def read_manifest(path: str) -> list[dict]:
    root = os.path.dirname(os.path.abspath(path))
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for key in ("features", "labels"):
                if rec.get(key) and not os.path.isabs(rec[key]):
                    rec[key] = os.path.join(root, rec[key])
            items.append(rec)
    return items


def write_manifest(path: str, records: list[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    root = os.path.dirname(os.path.abspath(path))
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            rec = dict(rec)
            for key in ("features", "labels"):
                # Paths given by callers are absolute or relative to the CWD; store them
                # relative to the manifest so a feature folder can be moved as a whole.
                if rec.get(key):
                    try:
                        rec[key] = os.path.relpath(os.path.abspath(rec[key]), root)
                    except ValueError:
                        pass
            f.write(json.dumps(rec) + "\n")


def load_features(path: str, start: int = 0, length: int | None = None) -> np.ndarray:
    arr = np.load(path, mmap_mode="r")
    end = arr.shape[0] if length is None else start + length
    return np.asarray(arr[start:end])


def load_labels(path: str | None, start: int = 0, length: int | None = None) -> dict[str, np.ndarray]:
    if not path or not os.path.exists(path):
        return {}
    with np.load(path) as z:
        out = {}
        for k in z.files:
            a = z[k]
            if k in ("vis", "seg_patch", "pos", "pos_valid") and a.ndim >= 1:
                end = a.shape[0] if length is None else start + length
                a = a[start:end]
            out[k] = a
    return out


class FeatureClipDataset(Dataset):
    """Fixed-length windows of `seq_len` steps cut from every video in a manifest."""

    def __init__(self, manifest: str, seq_len: int, stride: int = 8, train: bool = True,
                 load_label_arrays: bool = True, min_len: int | None = None):
        self.items = read_manifest(manifest)
        self.seq_len = seq_len
        self.train = train
        self.load_label_arrays = load_label_arrays
        self.windows: list[tuple[int, int]] = []
        min_len = seq_len if min_len is None else min_len
        for i, rec in enumerate(self.items):
            T = int(rec["T"])
            if T < min_len:
                continue
            if T <= seq_len:
                self.windows.append((i, 0))
                continue
            starts = list(range(0, T - seq_len + 1, stride))
            if starts[-1] != T - seq_len:
                starts.append(T - seq_len)
            self.windows += [(i, s) for s in starts]
        if not self.windows:
            raise ValueError(f"No usable clips in {manifest} (seq_len={seq_len})")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        i, s = self.windows[idx]
        rec = self.items[i]
        T = int(rec["T"])
        L = min(self.seq_len, T)
        if self.train and T > L:
            s = int(np.clip(s + np.random.randint(-4, 5), 0, T - L))
        feats = torch.from_numpy(load_features(rec["features"], s, L).astype(np.float16))
        sample: dict[str, Any] = {"features": feats, "id": rec["id"], "start": s}
        if self.load_label_arrays and rec.get("labels"):
            for k, v in load_labels(rec["labels"], s, L).items():
                sample[k] = torch.from_numpy(np.asarray(v))
        return sample


def collate_clips(batch: list[dict]) -> dict[str, Any]:
    """Stacks features; pads label arrays along the object axis (vis, pos)."""
    out: dict[str, Any] = {
        "features": torch.stack([b["features"] for b in batch]),
        "id": [b["id"] for b in batch],
        "start": torch.tensor([b["start"] for b in batch]),
    }
    if all("vis" in b for b in batch):
        O = max(b["vis"].shape[1] for b in batch)
        T = batch[0]["vis"].shape[0]
        vis = torch.zeros(len(batch), T, O)
        for i, b in enumerate(batch):
            vis[i, :, : b["vis"].shape[1]] = b["vis"].float()
        out["vis"] = vis
    if all("seg_patch" in b for b in batch):
        out["seg_patch"] = torch.stack([b["seg_patch"].long() for b in batch])
    return out


class FullVideoDataset(Dataset):
    """Whole videos (variable length); use batch_size=1 or group by length."""

    def __init__(self, manifest: str, load_label_arrays: bool = True, max_len: int | None = None):
        self.items = read_manifest(manifest)
        self.load_label_arrays = load_label_arrays
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.items[idx]
        feats = load_features(rec["features"], 0, self.max_len)
        sample = {"features": torch.from_numpy(feats.astype(np.float16)), "id": rec["id"],
                  "meta": rec.get("meta", {}), "record": rec}
        if self.load_label_arrays and rec.get("labels"):
            sample["labels"] = load_labels(rec["labels"], 0, self.max_len)
        return sample
