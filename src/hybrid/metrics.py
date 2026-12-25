"""Validation-only decision tuning and calibration, then frozen split metrics."""

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score


def _binary_inputs(logits: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate matching [N] scores and binary labels before ranking or fitting."""
    scores = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(y)
    if scores.ndim != 1 or scores.shape != labels.shape:
        raise ValueError("Expected logits and labels with the same shape [N]")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite logits")
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("A split must contain both classes, 0 and 1")
    return scores, labels.astype(np.float64, copy=False)


def ranking_metrics(logits: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Rank raw logits [N] directly, avoiding probability saturation and ties."""
    scores, labels = _binary_inputs(logits, y)
    return {
        "pr_auc": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def tune_threshold(logits: np.ndarray, y: np.ndarray) -> float:
    """Maximize validation F1 with inclusive decisions and higher-score tie breaks."""
    scores, labels = _binary_inputs(logits, y)  # [N_val]
    order = np.argsort(-scores)
    ordered = scores[order]
    # Each tied group can only be accepted in full. Descending order makes argmax
    # choose the highest threshold among all equally good operating points.
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])  # [K] distinct scores
    tp = labels[order].cumsum()[ends]
    f1 = 2 * tp / (ends + 1 + labels.sum())  # [K]
    last = ends[f1.argmax()]
    high = ordered[last]
    if last + 1 == len(ordered):
        return float(high)  # All rows accepted, no lower score to interpolate with.
    low = ordered[last + 1]
    midpoint = 0.5 * high + 0.5 * low
    return float(midpoint if midpoint > low else high)


def fit_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit unregularised logistic regression on [N_val] scores in float64."""
    scores, labels = _binary_inputs(logits, y)
    center, scale = scores.mean(), scores.std()
    if scale > 0:
        # Standardizing the input conditions the two-parameter fit for narrow logits.
        x = (scores - center) / scale  # [N_val]

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            z = params[0] * x + params[1]  # [N_val]
            residual = expit(z) - labels
            loss = np.logaddexp(0.0, np.where(labels == 1, -z, z)).mean()
            gradient = np.array([(x * residual).mean(), residual.mean()])  # [2]
            return float(loss), gradient

        try:
            fit = minimize(
                objective, np.zeros(2), jac=True, method="BFGS",
                options={"gtol": 1e-8, "maxiter": 500},
            )
            slope = fit.x[0] / scale
            intercept = fit.x[1] - center * slope
            if fit.success and slope > 0 and np.isfinite([slope, intercept]).all():
                return float(slope), float(intercept)
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
            pass
    warnings.warn(
        "Platt fit failed or had a non-positive slope. Using identity calibration.",
        RuntimeWarning, stacklevel=2,
    )
    return 1.0, 0.0


def calibrated_probs(logits: np.ndarray, platt: tuple[float, float]) -> np.ndarray:
    """Convert [N] logits to [N] probabilities using a frozen slope and intercept."""
    slope, intercept = platt
    return expit(slope * np.asarray(logits, dtype=np.float64) + intercept)


def log_loss(scores: np.ndarray, labels: np.ndarray) -> float:
    """Stable unweighted binary log loss for [N] logits and labels, including extremes."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or scores.shape != labels.shape:
        raise ValueError("Expected matching logits and labels [N]")
    return float(np.logaddexp(0.0, np.where(labels == 1, -scores, scores)).mean())


def _probability_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute probability-sensitive metrics from [N] raw or calibrated scores."""
    probs = expit(scores)
    return {
        "brier_score": float(np.mean((probs - labels) ** 2)),
        "log_loss": log_loss(scores, labels),
        "mean_predicted_probability": float(probs.mean()),
    }


def evaluate(
    logits: np.ndarray, y: np.ndarray, threshold: float, platt: tuple[float, float]
) -> dict:
    """Evaluate [N] scores with frozen validation choices. No fitting occurs here."""
    scores, labels = _binary_inputs(logits, y)
    slope, intercept = platt
    if not np.isfinite([threshold, slope, intercept]).all() or slope <= 0:
        raise ValueError("Expected a finite threshold and positive, finite calibration")
    predicted = scores >= threshold  # [N]
    tp = int(labels[predicted].sum())
    fp = int(predicted.sum()) - tp
    fn = int(labels.sum()) - tp
    tn = len(labels) - tp - fp - fn
    return {
        **ranking_metrics(scores, labels),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "fraud_rate": float(labels.mean()),
        "raw": _probability_metrics(scores, labels),
        "calibrated": _probability_metrics(slope * scores + intercept, labels),
        "threshold": {
            "logit": float(threshold),
            "raw_probability": float(expit(threshold)),
            "calibrated_probability": float(expit(slope * threshold + intercept)),
        },
    }
