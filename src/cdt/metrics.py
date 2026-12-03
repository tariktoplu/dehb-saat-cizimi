"""Metrikler, bootstrap güven aralıkları, Wilson aralığı, permütasyon testi."""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import norm
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    div = lambda a, b: float(a / b) if b else float("nan")
    return {
        "auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
        "precision": div(tp, tp + fp), "fpr": div(fp, fp + tn),
        "accuracy": div(tp + tn, len(y)),
        "f1_dehb": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "pr_auc_dehb": float(average_precision_score(y, p)) if both else float("nan"),
        "pr_auc_saglam": float(average_precision_score(1 - y, 1 - p)) if both else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _metric(y: np.ndarray, p: np.ndarray, metric: str) -> float:
    if metric == "auc":
        return float(roc_auc_score(y, p))
    pred = (p >= 0.5).astype(int)
    if metric == "bal_acc":
        return float(balanced_accuracy_score(y, pred))
    if metric == "mcc":
        return float(matthews_corrcoef(y, pred))
    return compute_metrics(y, p)[metric]


def _stratified_resample(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    idx = []
    for c in (0, 1):
        pos = np.flatnonzero(y == c)
        idx.append(rng.choice(pos, len(pos), replace=True))
    return np.concatenate(idx)


def bootstrap_ci(y_true, y_prob, metric: str, n_boot: int = 2000, seed: int = 42,
                 alpha: float = 0.05) -> tuple[float, float]:
    y, p = np.asarray(y_true).astype(int), np.asarray(y_prob, float)
    rng = np.random.default_rng(seed)
    vals = [_metric(y[i], p[i], metric) for i in (_stratified_resample(y, rng) for _ in range(n_boot))]
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = norm.ppf(1 - alpha / 2)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def paired_bootstrap_delta(y_true, p_a, p_b, metric: str = "auc", n_boot: int = 2000,
                           seed: int = 42) -> tuple[float, float, float]:
    y = np.asarray(y_true).astype(int)
    a, b = np.asarray(p_a, float), np.asarray(p_b, float)
    point = compute_metrics(y, a)[metric] - compute_metrics(y, b)[metric]
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n_boot):
        i = _stratified_resample(y, rng)
        ds.append(_metric(y[i], a[i], metric) - _metric(y[i], b[i], metric))
    lo, hi = np.nanpercentile(ds, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def permutation_pvalue(score_fn: Callable[[np.ndarray], float], y: np.ndarray, n_perm: int = 1000,
                       seed: int = 42) -> float:
    """score_fn(etiketler) → skor. p = (1 + #{perm ≥ gözlenen}) / (1 + n_perm)."""
    y = np.asarray(y)
    obs = score_fn(y)
    rng = np.random.default_rng(seed)
    ge = sum(score_fn(rng.permutation(y)) >= obs for _ in range(n_perm))
    return float((1 + ge) / (1 + n_perm))


def expected_calibration_error(y_true, y_prob, n_bins: int = 5) -> float:
    """Eşit aralıklı olasılık kutularında Beklenen Kalibrasyon Hatası (ECE)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for i in range(int(n_bins)):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == int(n_bins) - 1 else p < hi)
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)
