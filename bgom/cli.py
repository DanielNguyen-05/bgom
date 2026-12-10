"""Single command-line entry point:  `bgom <command> ...`  (or `python -m bgom <command> ...`).

  Data       make-synthetic, make-video-list, extract
  Training   train-stage1, train
  Evaluation eval-intphys2, eval-occlusion, eval-probe, eval-vjepa2
  Reports    summarize, plot

`bgom <command> -h` lists the options of a command. Training commands take a YAML config plus
dotted overrides:  bgom train --config configs/base.yaml --set model.gate=sigmoid train.lr=1e-4
"""
from __future__ import annotations

import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(ROOT, "configs")


def _device(dev: str | None) -> str:
    import torch
    return dev or ("cuda" if torch.cuda.is_available() else "cpu")


def _add_config(p: argparse.ArgumentParser, default: str) -> None:
    p.add_argument("--config", default=os.path.join(CONFIGS, default))
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="dotted overrides, e.g. model.gate=sigmoid train.max_steps=1000")


def _add_ckpt(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ckpt", required=True, help="trained BGOM checkpoint (final.pt / best.pt)")
    p.add_argument("--manifest", required=True, help="feature manifest.jsonl")
    p.add_argument("--out", required=True, help="output directory for the report")


def _write_json(out_dir: str, name: str, obj) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name), "w") as f:
        json.dump(obj, f, indent=2, default=float)


# ---------------------------------------------------------------------------------------------- data
def cmd_make_synthetic(a):
    from .data.synthetic import write_synthetic_split
    kw = dict(T=a.T, grid=(8, 16), D=32)
    print(write_synthetic_split(os.path.join(a.out, "train"), a.n_train, ("possible", "open_possible"), seed0=1, **kw))
    print(write_synthetic_split(os.path.join(a.out, "val"), a.n_val,
                                ("possible", "vanish", "open_possible", "open_vanish"), seed0=2, paired=True, **kw))
    print(write_synthetic_split(os.path.join(a.out, "probe"), a.n_probe, ("probe_present", "probe_absent"),
                                seed0=3, paired=True, **kw))


def cmd_make_video_list(a):
    from .data.video_list import make_video_list
    make_video_list(a.root, a.out, a.glob, a.kubric)


def cmd_extract(a):
    from .features.extract import extract, load_video_list, merge_parts
    if a.merge:
        merge_parts(a.out)
        return
    videos = load_video_list(a.videos, a.intphys2_root, a.split)
    extract(videos, a.out, encoder=a.encoder, device=_device(a.device), fps=a.fps, source_fps=a.source_fps,
            resize=a.resize, pool=a.pool, max_frames=a.max_frames, kubric_labels=a.kubric_labels,
            shard=a.shard, num_shards=a.num_shards, skip_existing=a.skip_existing)


# ------------------------------------------------------------------------------------------ training
def cmd_train_stage1(a):
    from .config import load_config
    from .training.stage1 import train_stage1
    print("final checkpoint:", train_stage1(load_config(a.config, a.set), _device(a.device)))


def cmd_train(a):
    from .config import load_config
    from .training.stage2 import train_bgom
    print("final checkpoint:", train_bgom(load_config(a.config, a.set), _device(a.device)))


# -------------------------------------------------------------------------------------------- eval
def cmd_eval_intphys2(a):
    from .eval.intphys2 import evaluate_intphys2, format_table
    from .training.stage2 import load_trained
    dev = _device(a.device)
    model, cfg = load_trained(a.ckpt, dev, a.set)
    rep = evaluate_intphys2(model, a.manifest, a.metadata, dev, cfg, a.out,
                            heldout_manifest=a.heldout_manifest, calib_metadata_csv=a.calib_metadata,
                            calib_manifest=a.calib_manifest)
    for kind in ("nll", "nll_nosigma", "l1"):
        print(f"\n## surprise = {kind} (matched pairs)\n" + format_table(rep, kind, "matched"))
    print("\nsummary:", json.dumps({k: rep[k]["matched"]["all"] for k in ("nll", "nll_nosigma", "l1")}))


def cmd_eval_occlusion(a):
    from .eval.occlusion_analysis import analyse
    from .training.stage2 import load_trained
    dev = _device(a.device)
    model, cfg = load_trained(a.ckpt, dev, a.set)
    rep = analyse(model, a.manifest, dev, cfg, a.max_videos)
    _write_json(a.out, "occlusion_report.json", rep)
    print(json.dumps({"voe_nll": rep["voe"]["nll"].get("all"), "voe_l1": rep["voe"]["l1"].get("all"),
                      "gate_auroc": rep["gate_visibility_auroc"],
                      "calibration_ece": rep["calibration"].get("ece")}, indent=2, default=float))


def cmd_eval_probe(a):
    from .eval.belief_probe import run_probe
    from .training.stage2 import load_trained
    dev = _device(a.device)
    model, _ = load_trained(a.ckpt, dev)
    rep = run_probe(model, a.manifest, dev, a.max_dt, a.threshold, step_seconds=a.step_seconds)
    _write_json(a.out, "belief_probe.json", rep)
    for name, r in rep.items():
        print(f"{name}: remembered for {r['memory_seconds']:.2f}s ({r['memory_steps'] + 1} steps)")


def cmd_eval_vjepa2(a):
    from .eval.vjepa2_baseline import run_baseline
    from .features.extract import load_video_list
    videos = load_video_list(a.videos, a.intphys2_root, a.split)
    meta = os.path.join(a.intphys2_root, a.split, "metadata.csv") if a.intphys2_root else None
    if meta and not os.path.exists(meta):      # Held-Out has no public metadata: scores only
        meta = None
    run_baseline(videos, a.out, _device(a.device), fps=a.fps, source_fps=a.source_fps, window=a.window,
                 context=a.context, stride=a.stride, resize=a.resize, intphys2_metadata=meta)


# ------------------------------------------------------------------------------------------ reports
def cmd_summarize(a):
    from .eval.report import summarize
    summarize(a.results, a.out)


def cmd_plot(a):
    from .eval.report import plot_runs
    plot_runs(a.runs, a.out, a.step_seconds)


# ------------------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bgom", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True, metavar="<command>")

    def add(name: str, fn, help: str, device: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help, description=help)
        p.set_defaults(func=fn)
        if device:
            p.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
        return p

    p = add("make-synthetic", cmd_make_synthetic, "write the CPU synthetic feature world (tests / smoke run)", False)
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n-train", type=int, default=400)
    p.add_argument("--n-val", type=int, default=60)
    p.add_argument("--n-probe", type=int, default=60)
    p.add_argument("--T", type=int, default=24)

    p = add("make-video-list", cmd_make_video_list, "JSONL video list from a folder (input of `extract`)", False)
    p.add_argument("--root", required=True)
    p.add_argument("--glob", default="*.mp4")
    p.add_argument("--kubric", action="store_true", help="each sub-directory with events.json is one clip")
    p.add_argument("--out", required=True)

    p = add("extract", cmd_extract, "extract frozen V-JEPA 2 / DINOv2 features to disk (GPU)")
    p.add_argument("--videos", help="JSONL list of videos")
    p.add_argument("--intphys2-root")
    p.add_argument("--split", default="Main", help="IntPhys 2 split: Main | Debug | HeldOut")
    p.add_argument("--out", required=True)
    p.add_argument("--encoder", default="vjepa2", help="vjepa2 | vjepa2-vith | dinov2")
    p.add_argument("--fps", type=float, default=8.0, help="resample videos to this fps (0 = native)")
    p.add_argument("--source-fps", type=float, default=None, help="fps of frame folders (Kubric)")
    p.add_argument("--resize", default="squash", choices=["squash", "crop"])
    p.add_argument("--pool", type=int, default=1, help="average-pool the patch grid by this factor")
    p.add_argument("--max-frames", type=int, default=0, help="truncate videos (0 = no limit)")
    p.add_argument("--kubric-labels", action="store_true", help="also write step-level labels from segmentation")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--merge", action="store_true", help="merge manifest.part*.jsonl into manifest.jsonl and exit")

    p = add("train-stage1", cmd_train_stage1, "stage 1: slot reader + feature decoder")
    _add_config(p, "stage1.yaml")
    p = add("train", cmd_train, "stage 2: train BGOM on frozen features")
    _add_config(p, "base.yaml")

    p = add("eval-intphys2", cmd_eval_intphys2, "IntPhys 2 pairwise accuracy (principle x difficulty)")
    _add_ckpt(p)
    p.add_argument("--metadata", required=True, help="IntPhys 2 <split>/metadata.csv")
    p.add_argument("--heldout-manifest")
    p.add_argument("--calib-manifest")
    p.add_argument("--calib-metadata")
    p.add_argument("--set", nargs="*", default=[], help="config overrides (e.g. surprise.reduce_time=mean)")

    p = add("eval-occlusion", cmd_eval_occlusion, "Kubric/synthetic occlusion analysis (VoE vs tau, Sigma, gate, ...)")
    _add_ckpt(p)
    p.add_argument("--max-videos", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[])

    p = add("eval-probe", cmd_eval_probe, "belief probe: how long a hidden object is remembered")
    _add_ckpt(p)
    p.add_argument("--max-dt", type=int, default=40)
    p.add_argument("--threshold", type=float, default=0.75)
    p.add_argument("--step-seconds", type=float, default=0.25, help="seconds per feature step (2 frames / fps)")

    p = add("eval-vjepa2", cmd_eval_vjepa2, "baseline: original V-JEPA 2 predictor surprise (no memory)")
    p.add_argument("--intphys2-root")
    p.add_argument("--split", default="Main")
    p.add_argument("--videos")
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--source-fps", type=float, default=None)
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--context", type=int, default=8)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--resize", default="squash")

    p = add("summarize", cmd_summarize, "results/<run>/seed*/ -> one Markdown table (mean ± std)", False)
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results/summary.md")

    p = add("plot", cmd_plot, "main figure comparing runs", False)
    p.add_argument("--runs", nargs="+", required=True, help="label=results_dir")
    p.add_argument("--out", default="results/figures")
    p.add_argument("--step-seconds", type=float, default=0.25)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
