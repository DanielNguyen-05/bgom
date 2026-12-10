"""Stage 1 trainer: slot reader + feature decoder (DINOSAUR / VideoSAUR style)."""
from __future__ import annotations

import os
import time

import torch
from torch.utils.data import DataLoader

from ..config import Config, save_config
from ..data.manifest import FeatureClipDataset, collate_clips
from ..models.stage1 import VideoSlotAutoencoder
from ..utils import (JsonlLogger, autocast_ctx, cosine_lr, count_parameters, get_logger,
                     load_checkpoint, save_checkpoint, seed_everything)


def build_stage1(cfg: Config) -> VideoSlotAutoencoder:
    return VideoSlotAutoencoder(
        feature_dim=int(cfg.data.feature_dim), slot_dim=int(cfg.model.slot_dim),
        num_slots=int(cfg.model.num_slots), grid=tuple(cfg.data.grid),
        iters=int(cfg.stage1.iters), decoder_hidden=int(cfg.stage1.decoder_hidden),
        decoder_layers=int(cfg.stage1.decoder_layers), predictor_depth=int(cfg.stage1.predictor_depth))


def train_stage1(cfg: Config, device: str | None = None) -> str:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(int(cfg.seed))
    out_dir = cfg.output_dir
    os.makedirs(out_dir, exist_ok=True)
    save_config(cfg, os.path.join(out_dir, "config.yaml"))
    log = get_logger("bgom.stage1", os.path.join(out_dir, "train.log"))
    jlog = JsonlLogger(os.path.join(out_dir, "metrics.jsonl"))

    ds = FeatureClipDataset(cfg.data.train_manifest, int(cfg.data.seq_len), int(cfg.data.window_stride),
                            train=True, load_label_arrays=False)
    dl = DataLoader(ds, batch_size=int(cfg.data.batch_size), shuffle=True, drop_last=True,
                    num_workers=int(cfg.data.num_workers), collate_fn=collate_clips,
                    pin_memory=device.startswith("cuda"), persistent_workers=int(cfg.data.num_workers) > 0)
    model = build_stage1(cfg).to(device)
    log.info(f"stage1 params: {count_parameters(model) / 1e6:.2f}M, windows: {len(ds)}")
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.stage1.lr), weight_decay=0.0)
    step = 0
    ckpt_path = os.path.join(out_dir, "stage1_last.pt")
    if cfg.train.get("resume") or os.path.exists(ckpt_path):
        path = cfg.train.get("resume") or ckpt_path
        st = load_checkpoint(path)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = int(st["step"])
        log.info(f"resumed from {path} at step {step}")

    max_steps = int(cfg.stage1.max_steps)
    t0 = time.time()
    model.train()
    while step < max_steps:
        for batch in dl:
            if step >= max_steps:
                break
            feats = batch["features"].to(device, non_blocking=True).float()
            lr = cosine_lr(step, float(cfg.stage1.lr), int(cfg.stage1.warmup_steps), max_steps)
            for g in opt.param_groups:
                g["lr"] = lr
            with autocast_ctx(device, cfg.train.amp):
                out = model(feats)
            loss = out["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
            opt.step()
            step += 1
            if step % int(cfg.train.log_every) == 0 or step == 1:
                with torch.no_grad():
                    A = out["attn"]
                    usage = (A.argmax(2, keepdim=True) == torch.arange(A.shape[2], device=A.device)
                             .view(1, 1, -1, 1)).float().mean((0, 1, 3))
                rec = {"step": step, "loss": loss.item(), "recon": out["recon"].item(), "v2s": out["v2s"].item(),
                       "attn_max": A.max(2).values.mean().item(), "lr": lr, "grad_norm": gn.item(),
                       "slots_used": int((usage > 0.01).sum().item()),
                       "it_per_s": step / max(1e-6, time.time() - t0)}
                jlog.log(rec)
                log.info(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
            if step % int(cfg.train.ckpt_every) == 0 or step == max_steps:
                save_checkpoint(ckpt_path, model=model.state_dict(), opt=opt.state_dict(), step=step,
                                config=cfg.to_dict())
    save_checkpoint(os.path.join(out_dir, "stage1_final.pt"), model=model.state_dict(), step=step,
                    config=cfg.to_dict())
    log.info("stage 1 done")
    return os.path.join(out_dir, "stage1_final.pt")
