"""Metrics with bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def binary_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {
        "auc": float(roc_auc_score(y, p)),
        "acc": float((pred == y).mean()),
        "nll": float(log_loss(y, p, labels=[0, 1])),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "n": int(len(y)),
    }


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney AUC via ranks (ties averaged); matches roc_auc_score."""
    from scipy.stats import rankdata

    r = rankdata(p)
    npos = y.sum()
    nneg = len(y) - npos
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def bootstrap_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> dict:
    """Percentile bootstrap over test patches for AUC and accuracy.

    Note: patches from the same slide are correlated, so this interval reflects patch-level
    sampling noise only and is narrower than a slide-level interval would be.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs, accs = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        aucs[b] = fast_auc(y[i], p[i])
        accs[b] = ((p[i] >= 0.5).astype(int) == y[i]).mean()
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "auc_ci": [float(np.percentile(aucs, lo)), float(np.percentile(aucs, hi))],
        "acc_ci": [float(np.percentile(accs, lo)), float(np.percentile(accs, hi))],
        "n_boot": n_boot,
    }


def paired_bootstrap_auc_diff(y, p_a, p_b, n_boot: int = 1000, seed: int = 0) -> dict:
    """AUC(a) - AUC(b) on the same resamples; returns mean, 95% CI and the share of resamples <= 0."""
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        d[b] = fast_auc(y[i], p_a[i]) - fast_auc(y[i], p_b[i])
    return {"diff": float(fast_auc(y, p_a) - fast_auc(y, p_b)),
            "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_le_0": float((d <= 0).mean())}
