"""Validation metrics for Role 3 (scikit-learn / NumPy only; no TensorFlow needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             log_loss, precision_recall_curve, roc_auc_score)


def compute_metrics(y_true, probs, threshold: float = 0.5) -> dict:
    """Threshold metrics at ``threshold`` plus threshold-free ROC-AUC / PR-AUC and prediction spread."""
    y = np.asarray(y_true).astype(int).ravel()
    p = np.clip(np.asarray(probs, dtype=float).ravel(), 1e-7, 1 - 1e-7)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    both = len(set(y.tolist())) == 2
    return {
        "loss": float(log_loss(y, p, labels=[0, 1])),
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float((recall + specificity) / 2),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "prob_mean": float(p.mean()), "prob_std": float(p.std()),
        "frac_pred_smoke": float(pred.mean()),
    }


def best_f1_threshold(y_true, probs) -> tuple[float, float]:
    """Threshold that maximises F1 on the given data. Choose it on validation only."""
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(probs, dtype=float).ravel()
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    if len(f1) == 0:
        return 0.5, 0.0
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def matched_prior_subset(y_true, positive_fraction: float, seed: int = 0) -> np.ndarray:
    """Indices of a validation subset whose smoke fraction is ``positive_fraction``.

    Used for models trained on 80/20 or 90/10 data: PR-AUC and F1 depend on how common
    smoke is, so they are only comparable when evaluated at the training prior. The same
    seed always gives the same subset.
    """
    y = np.asarray(y_true).astype(int).ravel()
    rng = np.random.default_rng(seed)
    neg = np.flatnonzero(y == 0)
    pos = np.flatnonzero(y == 1)
    n_pos = int(round(len(neg) * positive_fraction / (1 - positive_fraction)))
    n_pos = min(n_pos, len(pos))
    keep = np.concatenate([neg, rng.choice(pos, size=n_pos, replace=False)])
    return np.sort(keep)


OFFSET_BINS = [(-2400, -1801), (-1800, -901), (-900, -301), (-300, -1), (0, 299),
               (300, 899), (900, 1799), (1800, 2400)]


def offset_report(meta: pd.DataFrame, probs, threshold: float = 0.5) -> pd.DataFrame:
    """Accuracy by distance from smoke onset (``relative_smoke_s``, seconds).

    Labels come from timestamps, so images just after onset may show no visible smoke yet.
    If accuracy is good far from onset but poor near it, the limit is label ambiguity;
    if it is poor everywhere, the model has not learned the task.
    """
    t = meta["relative_smoke_s"].to_numpy()
    y = meta["_label"].to_numpy().astype(int)
    pred = (np.asarray(probs).ravel() >= threshold).astype(int)
    rows = []
    for lo, hi in OFFSET_BINS:
        m = (t >= lo) & (t <= hi)
        if m.any():
            rows.append({"offset_from_s": lo, "offset_to_s": hi, "label": int(y[m][0]),
                         "n": int(m.sum()), "accuracy": float((pred[m] == y[m]).mean()),
                         "mean_prob_smoke": float(np.asarray(probs).ravel()[m].mean())})
    return pd.DataFrame(rows)
