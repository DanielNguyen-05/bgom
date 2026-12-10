"""Metric helpers: AUROC, logistic-regression probes, ridge probes, credible-region calibration."""
from __future__ import annotations

import numpy as np
import torch


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under ROC (labels in {0,1}); ties handled by average ranks."""
    scores = np.asarray(scores, np.float64)
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort()
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 300) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Standardised L2 logistic regression with L-BFGS. Returns (w, b, mean, std)."""
    mean, std = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mean) / std, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach()), mean, std


def predict_logreg(model, X: np.ndarray) -> np.ndarray:
    w, b, mean, std = model
    return 1.0 / (1.0 + np.exp(-(((X - mean) / std) @ w + b)))


def cv_logreg_accuracy(X: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5,
                       l2: float = 1e-3, seed: int = 0) -> float:
    """Group k-fold accuracy (groups keep both worlds of a probe pair in the same fold)."""
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    folds = max(2, min(folds, len(ug)))
    fold_of = {g: i % folds for i, g in enumerate(ug)}
    f = np.array([fold_of[g] for g in groups])
    correct, total = 0, 0
    for i in range(folds):
        tr, te = f != i, f == i
        if tr.sum() == 0 or te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        m = fit_logreg(X[tr], y[tr], l2)
        p = predict_logreg(m, X[te]) > 0.5
        correct += int((p == y[te].astype(bool)).sum())
        total += int(te.sum())
    return correct / total if total else float("nan")


def fit_ridge(X: np.ndarray, Y: np.ndarray, l2: float = 1e-2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, std = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mean) / std
    Xs = np.concatenate([Xs, np.ones((len(Xs), 1))], 1)
    W = np.linalg.solve(Xs.T @ Xs + l2 * len(Xs) * np.eye(Xs.shape[1]), Xs.T @ Y)
    return W, mean, std


def predict_ridge(model, X: np.ndarray) -> np.ndarray:
    W, mean, std = model
    Xs = (X - mean) / std
    return np.concatenate([Xs, np.ones((len(Xs), 1))], 1) @ W


def credible_region_hits(logpi: np.ndarray, target_patch: int, levels: np.ndarray) -> np.ndarray:
    """For a footprint distribution over patches, is `target_patch` inside the smallest region
    holding >= p of the mass, for each p in levels?  -> bool [len(levels)]"""
    p = np.exp(logpi - logpi.max())
    p = p / p.sum()
    order = np.argsort(-p)
    cum = np.cumsum(p[order])
    rank = int(np.nonzero(order == target_patch)[0][0])
    # mass needed to include the target = cumulative mass up to and including its rank
    need = cum[rank]
    return need <= levels + 1e-9


def calibration_from_hits(hits: np.ndarray, levels: np.ndarray) -> dict:
    """hits [E, L] -> per-level hit rate and expected calibration error |p - hit rate|."""
    if len(hits) == 0:
        return {"levels": levels.tolist(), "hit_rate": [], "ece": float("nan"), "n": 0}
    rate = hits.mean(0)
    return {"levels": levels.tolist(), "hit_rate": rate.tolist(),
            "ece": float(np.abs(rate - levels).mean()), "n": int(len(hits))}
