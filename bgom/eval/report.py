"""Collect results across runs: Markdown summary table (mean +- std over seeds) and the main figure."""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np

# (column title, file relative to results/<run>/seed<s>/, key path inside the JSON, scale)
COLUMNS = [
    ("IntPhys2 NLL", "intphys2/intphys2_report.json", ("nll", "matched", "all", "acc"), 100),
    ("IntPhys2 L1", "intphys2/intphys2_report.json", ("l1", "matched", "all", "acc"), 100),
    ("Kubric VoE occl.", "kubric/occlusion_report.json", ("voe", "nll", "family/occluded", "acc"), 100),
    ("Kubric VoE open", "kubric/occlusion_report.json", ("voe", "nll", "family/open", "acc"), 100),
    ("gate AUROC", "kubric/occlusion_report.json", ("gate_visibility_auroc",), 1),
    ("calib. ECE", "kubric/occlusion_report.json", ("calibration", "ece"), 1),
    ("memory (s)", "probe/belief_probe.json", ("bgom", "memory_seconds"), 1),
]


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def _load(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def summarize(results: str = "results", out: str = "results/summary.md") -> str:
    rows = defaultdict(lambda: defaultdict(list))
    for seed_dir in sorted(glob.glob(os.path.join(results, "*", "seed*"))):
        name = os.path.basename(os.path.dirname(seed_dir))
        for col, rel, path, scale in COLUMNS:
            f = os.path.join(seed_dir, rel)
            if os.path.exists(f):
                with open(f) as fh:
                    v = _get(json.load(fh), *path)
                if isinstance(v, (int, float)) and v == v:
                    rows[name][col].append(v * scale)
    lines = ["| run | " + " | ".join(c for c, *_ in COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for name in sorted(rows, key=lambda n: (n != "main", n)):
        cells = []
        for col, *_ in COLUMNS:
            v = rows[name][col]
            cells.append(f"{np.mean(v):.2f} ± {np.std(v):.2f} (n={len(v)})" if v else "-")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        fh.write(table + "\n")
    print(table)
    return table


def plot_runs(runs: list[str], out: str = "results/figures", step_seconds: float = 0.25) -> str:
    """runs: ["label=results_dir", ...]. Main figure: VoE vs tau, Sigma and gate vs time hidden, probe."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out, exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    probe = None
    for spec in runs:
        label, d = spec.split("=", 1)
        occ = _load(os.path.join(d, "kubric", "occlusion_report.json"))
        probe = _load(os.path.join(d, "probe", "belief_probe.json"))
        if occ:
            taus = sorted((k for k in occ["voe"]["nll"] if k.startswith("tau/occluded/")),
                          key=lambda k: int(k.split("/")[-1]))
            ax[0].plot([int(k.split("/")[-1]) * step_seconds for k in taus],
                       [occ["voe"]["nll"][k]["acc"] for k in taus], marker="o", label=label)
            s = occ["sigma_vs_hidden_steps"]
            ax[1].plot([int(k) * step_seconds for k in s], list(s.values()), label=label)
            g = occ["gate_vs_hidden_steps"]
            ax[2].plot([int(k) * step_seconds for k in g], list(g.values()), label=label)
        if probe:
            c = probe["bgom"]["accuracy_vs_dt"]
            ax[3].plot([int(k) * step_seconds for k in c], list(c.values()), label=label)
    if probe:
        c = probe["encoder"]["accuracy_vs_dt"]
        ax[3].plot([int(k) * step_seconds for k in c], list(c.values()), "k--", label="encoder (no memory)")
    titles = ["VoE accuracy vs occlusion length (s)", "mean log Σ̄ of hidden object vs time hidden (s)",
              "gate of hidden object vs time hidden (s)", "belief probe accuracy vs time hidden (s)"]
    for axis, t in zip(ax, titles):
        axis.set_title(t, fontsize=9)
        axis.legend(fontsize=7)
    ax[0].axhline(0.5, color="gray", lw=0.5)
    ax[3].axhline(0.5, color="gray", lw=0.5)
    fig.tight_layout()
    path = os.path.join(out, "occlusion_curves.png")
    fig.savefig(path, dpi=150)
    print("saved", path)
    return path
