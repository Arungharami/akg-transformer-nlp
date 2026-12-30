"""Multiclass temperature scaling and calibration metrics; fit only on calibration data."""
import numpy as np
from scipy.special import log_softmax
from scipy.optimize import minimize_scalar


def _validate(logits, labels=None):
    x = np.asarray(logits, dtype=float)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite [examples, classes] logits")
    if labels is not None:
        y = np.asarray(labels)
        if y.shape != (len(x),) or not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y >= x.shape[1])):
            raise ValueError("Invalid class indices")
    return x


def probabilities(logits, temperature=1.0):
    logits = _validate(logits)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    return np.exp(log_softmax(logits / temperature, axis=1))


def fit_temperature(logits, labels):
    x = _validate(logits, labels)
    y = np.asarray(labels)
    def nll(log_t):
        return -log_softmax(x / np.exp(log_t), axis=1)[np.arange(len(y)), y].mean()
    result = minimize_scalar(nll, bounds=(-4, 4), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature optimization failed")
    # Include identity so calibration NLL cannot worsen on the fitting split.
    return float(np.exp(result.x)) if result.fun <= nll(0) else 1.0


def metrics(probs, labels, bins=15):
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels)
    _validate(p, y)
    if np.any(p < 0) or not np.allclose(p.sum(axis=1), 1) or bins < 1:
        raise ValueError("Invalid probabilities/bins")
    pred = p.argmax(axis=1)
    confidence = p.max(axis=1)
    correct = pred == y
    idx = np.minimum((confidence*bins).astype(int), bins-1)
    ece = 0.0
    reliability = []
    for b in range(bins):
        mask = idx == b
        if mask.any():
            acc = float(correct[mask].mean())
            conf = float(confidence[mask].mean())
            ece += float(mask.mean())*abs(acc-conf)
            reliability.append({"bin": b, "count": int(mask.sum()), "accuracy": acc, "confidence": conf})
    onehot = np.eye(p.shape[1])[y]
    order = np.argsort(-confidence, kind="stable")
    # Treat exact confidence ties as one threshold; compute step-weighted area.
    ends = np.r_[np.flatnonzero(np.diff(confidence[order])), len(y)-1]
    risks = np.cumsum(~correct[order])[ends]/(ends+1)
    coverage = (ends+1)/len(y)
    aurc = float(np.sum(risks*np.diff(np.r_[0,coverage])))
    return {"nll": float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean()),
            "brier_multiclass": float(np.square(p-onehot).sum(axis=1).mean()),
            "ece": ece, "aurc_step": aurc,
            "mean_confidence": float(confidence.mean()), "reliability": reliability,
            "risk_coverage": [{"coverage":float(c),"risk":float(r)} for c,r in zip(coverage,risks)]}
