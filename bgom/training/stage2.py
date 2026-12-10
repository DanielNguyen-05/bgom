"""Stage 2 trainer: BGOM on frozen features, no decoder, no visibility labels (by default)."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import Config, save_config
from ..data.manifest import FeatureClipDataset, collate_clips
from ..models.bgom import BGOM, build_bgom
from ..utils import (JsonlLogger, autocast_ctx, cosine_lr, count_parameters, get_logger,
                     load_checkpoint, save_checkpoint, seed_everything)
from .losses import total_loss
from .occlusion import apply_feature_occlusion, find_data_occlusion_events


def prepare_model(cfg: Config, device: str, log=None) -> BGOM:
    model = build_bgom(cfg)
    ck = cfg.model.get("stage1_ckpt")
    if ck:
        st = load_checkpoint(ck)
        model.load_stage1(st["model"])
        if log:
            log.info(f"loaded stage-1 reader from {ck}")
    elif log:
        log.warning("no stage1_ckpt given: slot reader is randomly initialised (OK only for tests)")
    model.freeze_stage1(bool(cfg.model.get("freeze_kv", True)) and bool(ck),
                        bool(cfg.model.get("train_wq", False)))
    return model.to(device)


def _data_events(out: dict, batch: dict, min_steps: int) -> tuple[list, torch.Tensor | None, torch.Tensor | None]:
    """Real occlusion events from labels (Kubric). Returns loss events + visibility targets."""
    if "vis" not in batch or "seg_patch" not in batch:
        return [], None, None
    A = out["A"].detach().float().cpu().numpy()              # [B, T-1, K, N] for t = 1..T-1
    A0 = out["init"]["A"].detach().float().cpu().numpy()[:, None]
    A = np.concatenate([A0, A], 1)                            # [B, T, K, N]
    bg = out["bg"].detach().cpu().numpy()
    vis = batch["vis"].numpy()
    seg = batch["seg_patch"].numpy()
    B, T, K = A.shape[:3]
    vt = torch.zeros(B, T, K)
    vm = torch.zeros(B, T, K)
    events = []
    for b in range(B):
        for (_o, k, start, reapp) in find_data_occlusion_events(vis[b], seg[b], A[b], bg[b], min_steps):
            events.append((b, k, reapp - 1))
            vm[b, start:reapp, k] = 1
            vt[b, start - 1, k] = 1
            vm[b, start - 1, k] = 1
            if reapp < T:
                vt[b, reapp, k] = 1
                vm[b, reapp, k] = 1
    return events, vt, vm


@torch.no_grad()
def evaluate(model: BGOM, cfg: Config, device: str, max_videos: int = 200) -> dict:
    from ..eval.voe import pair_accuracy_from_meta, score_manifest
    manifest = cfg.data.get("val_manifest")
    if not manifest or not os.path.exists(manifest):
        return {}
    res = score_manifest(model, manifest, device, kinds=("nll", "l1"),
                         exclude_bg=bool(cfg.surprise.exclude_bg), reduce_time=cfg.surprise.reduce_time,
                         skip_first=int(cfg.surprise.skip_first), max_videos=max_videos)
    metrics = {}
    for kind, sc in res["scores"].items():
        acc = pair_accuracy_from_meta(res["records"], sc)
        for k, v in acc.items():
            if not k.startswith("tau/"):
                metrics[f"val/{kind}/{k}"] = v["acc"]
    model.train()
    return metrics


def train_bgom(cfg: Config, device: str | None = None) -> str:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(int(cfg.seed))
    out_dir = cfg.output_dir
    os.makedirs(out_dir, exist_ok=True)
    save_config(cfg, os.path.join(out_dir, "config.yaml"))
    log = get_logger("bgom.stage2", os.path.join(out_dir, "train.log"))
    jlog = JsonlLogger(os.path.join(out_dir, "metrics.jsonl"))
    wandb_run = None
    if cfg.train.get("wandb"):
        import wandb
        wandb_run = wandb.init(project=cfg.train.wandb_project, config=cfg.to_dict(),
                               name=os.path.basename(out_dir.rstrip("/")))

    occ_src = cfg.occlusion.source
    need_labels = occ_src in ("data", "both") or float(cfg.loss.get("lambda_vis", 0)) > 0
    ds = FeatureClipDataset(cfg.data.train_manifest, int(cfg.data.seq_len), int(cfg.data.window_stride),
                            train=True, load_label_arrays=need_labels and bool(cfg.data.load_labels))
    nw = int(cfg.data.num_workers)
    dl = DataLoader(ds, batch_size=int(cfg.data.batch_size), shuffle=True, drop_last=True, num_workers=nw,
                    collate_fn=collate_clips, pin_memory=device.startswith("cuda"), persistent_workers=nw > 0)

    model = prepare_model(cfg, device, log)
    params = [p for p in model.parameters() if p.requires_grad]
    log.info(f"BGOM params: total {count_parameters(model) / 1e6:.2f}M, "
             f"trainable {sum(p.numel() for p in params) / 1e6:.2f}M, windows {len(ds)}")
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": float(cfg.train.weight_decay)},
                             {"params": no_decay, "weight_decay": 0.0}], lr=float(cfg.train.lr))
    step = 0
    last = os.path.join(out_dir, "last.pt")
    resume = cfg.train.get("resume") or (last if os.path.exists(last) else None)
    if resume:
        st = load_checkpoint(resume)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = int(st["step"])
        log.info(f"resumed from {resume} at step {step}")

    gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 17)
    max_steps = int(cfg.train.max_steps)
    grid = tuple(cfg.data.grid)
    best = -1.0
    t0 = time.time()
    model.train()
    while step < max_steps:
        for batch in dl:
            if step >= max_steps:
                break
            feats = batch["features"].to(device, non_blocking=True).float()
            events: list = []
            vis_t = vis_m = None
            if occ_src in ("feature", "both") and float(cfg.loss.lambda_occ) + float(cfg.loss.get("lambda_vis", 0)) > 0:
                with torch.no_grad(), autocast_ctx(device, cfg.train.amp):
                    clean = model(feats, keep=("A",))
                A_full = torch.cat([clean["init"]["A"].unsqueeze(1), clean["A"]], 1).float().cpu()
                feats_cpu, fev, vt, vm = apply_feature_occlusion(feats.cpu(), A_full, clean["bg"].cpu(), grid,
                                                                 cfg.occlusion, gen)
                feats = feats_cpu.to(device)
                events += [(e.batch, e.slot, e.reappear - 1) for e in fev]
                vis_t, vis_m = vt[:, 1:].to(device), vm[:, 1:].to(device)

            lr = cosine_lr(step, float(cfg.train.lr), int(cfg.train.warmup_steps), max_steps)
            for g in opt.param_groups:
                g["lr"] = lr
            with autocast_ctx(device, cfg.train.amp):
                out = model(feats)
            if occ_src in ("data", "both"):
                dev_events, dvt, dvm = _data_events(out, batch, int(cfg.occlusion.min_steps))
                events += dev_events
                if dvt is not None:
                    dvt, dvm = dvt[:, 1:].to(device), dvm[:, 1:].to(device)
                    if vis_t is None:
                        vis_t, vis_m = dvt, dvm
                    else:
                        vis_t = torch.where(dvm > 0, dvt, vis_t)
                        vis_m = torch.maximum(vis_m, dvm)
            loss, stats = total_loss(model, out, cfg.loss, step, events, vis_t, vis_m,
                                     int(cfg.occlusion.get("reappear_steps", 2)))
            if not torch.isfinite(loss):
                log.warning(f"non-finite loss at step {step}: {stats}; skipping batch")
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, float(cfg.train.grad_clip))
            opt.step()
            step += 1

            if step % int(cfg.train.log_every) == 0 or step == 1:
                with torch.no_grad():
                    fg = (1.0 - out["bg"]).unsqueeze(1)
                    rec = {"step": step, "lr": lr, "grad_norm": float(gn),
                           "gate_mean": float((out["gate"] * fg).sum() / fg.expand_as(out["gate"]).sum()),
                           "c_mean": float(out["c"].mean()), "logR_mean": float(out["logR"].mean()),
                           "logS_bar_mean": float(out["logS_bar"].mean()), "logQ_mean": float(out["logQ"].mean()),
                           "n_occ_events": len(events), "it_per_s": step / max(1e-6, time.time() - t0)}
                    rec.update({k: float(v) for k, v in stats.items()})
                jlog.log(rec)
                if wandb_run:
                    wandb_run.log(rec, step=step)
                log.info(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
            if step % int(cfg.train.eval_every) == 0 or step == max_steps:
                metrics = evaluate(model, cfg, device)
                if metrics:
                    metrics["step"] = step
                    jlog.log(metrics)
                    if wandb_run:
                        wandb_run.log(metrics, step=step)
                    log.info("eval " + json.dumps(metrics))
                    key = "val/nll/all"
                    if metrics.get(key, -1) > best:
                        best = metrics[key]
                        save_checkpoint(os.path.join(out_dir, "best.pt"), model=model.state_dict(), step=step,
                                        config=cfg.to_dict(), metrics=metrics)
            if step % int(cfg.train.ckpt_every) == 0 or step == max_steps:
                save_checkpoint(last, model=model.state_dict(), opt=opt.state_dict(), step=step, config=cfg.to_dict())
    final = os.path.join(out_dir, "final.pt")
    save_checkpoint(final, model=model.state_dict(), step=step, config=cfg.to_dict())
    log.info("stage 2 done")
    if wandb_run:
        wandb_run.finish()
    return final


def load_trained(ckpt_path: str, device: str = "cpu", overrides: list[str] | None = None) -> tuple[BGOM, Config]:
    """Rebuild a trained BGOM from its checkpoint (config is stored inside)."""
    from ..config import load_config
    st = load_checkpoint(ckpt_path)
    cfg = load_config(None, overrides, base=st["config"])
    model = build_bgom(cfg)
    model.load_state_dict(st["model"])
    return model.to(device).eval(), cfg
