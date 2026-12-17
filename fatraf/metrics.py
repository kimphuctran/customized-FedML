"""Threshold calibration and unadjusted, window-level anomaly metrics."""

from numbers import Real

import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata


def _scores(values):
    values = np.asarray(values)
    if values.ndim != 1 or not values.size or values.dtype.kind not in "iuf":
        raise ValueError("scores must be a nonempty vector of real numbers")
    values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    return values


def kqp(scores, q):
    """Estimate the (1 - q) quantile of calibration scores using ATRAF's KQp.

    Normalize the Gaussian mass on [0, 1] so the estimate stays in range,
    even for small calibration sets or quantiles near the boundary.
    """
    values = _scores(scores)
    if not isinstance(q, Real) or not 0 < q < 1:
        raise ValueError("q must be strictly between 0 and 1")
    q = float(q)
    n = values.size
    p = 1 - q
    h = np.sqrt(p * q / (n + 1))
    if h == 0:
        raise ValueError("q is too close to a boundary for KQp")

    # Evaluate each shared bin edge once, instead of two CDF calls per score.
    edges = np.arange(n + 1, dtype=np.float64) / n
    weights = np.diff(ndtr((edges - p) / h))
    ordered = np.sort(values)
    estimate = np.average(ordered, weights=weights)
    return float(np.clip(estimate, ordered[0], ordered[-1]))


def evaluate(scores, labels, threshold):
    """Score alarms strictly above threshold, without label-based expansion.

    Undefined precision, recall and F1 are reported as zero. ROC AUC uses the
    continuous scores, counts ties as half a win and is None for one class.
    """
    values = _scores(scores)
    labels = np.asarray(labels)
    if labels.shape != values.shape or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("labels must contain one binary value per score")
    if not isinstance(threshold, Real) or not np.isfinite(threshold):
        raise ValueError("threshold must be a finite scalar")

    actual = labels.astype(bool, copy=False)
    alarms = values > threshold
    positives = int(np.count_nonzero(actual))
    negatives = values.size - positives
    tp = int(np.count_nonzero(alarms & actual))
    fp = int(np.count_nonzero(alarms)) - tp
    fn = positives - tp

    auc = None
    if positives and negatives:
        # Mann–Whitney rank sum gives the exact empirical ROC AUC.
        ranks = rankdata(values, method="average")
        wins = ranks[actual].sum() - positives * (positives + 1) / 2
        auc = float(wins / (positives * negatives))

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": negatives - fp,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / positives if positives else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "roc_auc": auc,
    }
