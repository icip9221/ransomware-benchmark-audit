"""Evaluation metrics shared across experiments.

Started in Phase 2 with the AUROC/bootstrap-CI helpers E2 needs; Phase 3
adds mcc/f1_rw/aupr/tpr_at_fpr/wilson_ci/coverage_at for E3+.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)


def auroc_oriented(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, int]:
    """AUROC of ``scores`` predicting ``y_true``, oriented so the result is >= 0.5.

    Returns ``(auroc, orientation)``: orientation is +1 if higher scores
    predict the positive class, -1 if lower scores do (mathematically,
    ``AUROC(y, -s) == 1 - AUROC(y, s)``, so this just picks whichever sign
    is more informative rather than assuming a direction per statistic).
    """
    auc = roc_auc_score(y_true, scores)
    if auc < 0.5:
        return 1.0 - auc, -1
    return auc, 1


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    orientation: int = 1,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI for AUROC, resampling items with replacement."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = np.asarray(scores) * orientation
    n = len(y_true)
    boot_aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        boot_aucs.append(roc_auc_score(y_b, scores[idx]))
    if not boot_aucs:
        return float("nan"), float("nan")
    lo, hi = np.percentile(boot_aucs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def decision_scores(estimator, X) -> np.ndarray:
    """Score array for ROC/PR curves: ``decision_function`` if available, else ``predict_proba[:, 1]``.

    Works on a fitted sklearn ``Pipeline`` too (it delegates to the final
    step, chaining every prior step's ``transform`` automatically).
    """
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X)).ravel()
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X))[:, 1]
    raise AttributeError(f"{type(estimator)} has neither decision_function nor predict_proba")


def mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Matthews correlation coefficient — the primary metric (Sec 4.5)."""
    return float(matthews_corrcoef(y_true, y_pred))


def f1_rw(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 of the ransomware (positive) class."""
    return float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))


def aupr(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve (average precision)."""
    return float(average_precision_score(y_true, scores))


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve."""
    return float(roc_auc_score(y_true, scores))


def select_threshold_at_fpr(y_val: np.ndarray, scores_val: np.ndarray, target_fpr: float = 0.01) -> float:
    """Pick a decision threshold on a validation set achieving FPR <= target_fpr.

    Chosen on an internal validation split of the train fold — never on
    the fold's held-out test set (the study protocol Sec 4.6 rule 4).
    """
    fpr_arr, _tpr_arr, thr_arr = roc_curve(y_val, scores_val)
    idx = np.searchsorted(fpr_arr, target_fpr, side="right") - 1
    idx = max(idx, 0)
    return float(thr_arr[idx])


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """True positive rate at a threshold chosen elsewhere (see :func:`select_threshold_at_fpr`)."""
    y_pred = scores >= threshold
    y_true = np.asarray(y_true).astype(bool)
    tp = int(np.sum(y_pred & y_true))
    fn = int(np.sum(~y_pred & y_true))
    return tp / (tp + fn) if (tp + fn) > 0 else float("nan")


def fpr(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """False positive rate (on the goodware/negative class) at a given threshold."""
    y_pred = scores >= threshold
    y_true = np.asarray(y_true).astype(bool)
    fp = int(np.sum(y_pred & ~y_true))
    tn = int(np.sum(~y_pred & ~y_true))
    return fp / (fp + tn) if (fp + tn) > 0 else float("nan")


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def coverage_at(per_group_metric: np.ndarray, threshold: float = 0.9) -> float:
    """Fraction of groups (e.g. per-family recall) at or above ``threshold``.

    Design decision: the study protocol Sec 4.5 lists "Coverage@0.9"
    among the LOFO summary stats without a precise definition. Interpreted
    here as "in what fraction of held-out families/folds does the metric
    reach >= 0.9" — e.g. applied to per-family recall. Flagged for
    confirmation before it appears in a table.
    """
    values = np.asarray(per_group_metric)
    if len(values) == 0:
        return float("nan")
    return float(np.mean(values >= threshold))
