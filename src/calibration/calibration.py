"""Post-hoc probability calibration."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def temperature_scale(logits: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    scaled = logits / max(float(temperature), 1e-8)
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y_true, class_labels) -> float:
    logits = np.asarray(logits, dtype=float)
    labels = list(class_labels)
    targets = np.asarray([labels.index(label) for label in y_true])

    def objective(temperature: float) -> float:
        probabilities = temperature_scale(logits, temperature)
        selected = probabilities[np.arange(len(targets)), targets]
        return float(-np.log(np.clip(selected, 1e-12, 1.0)).mean())

    result = minimize_scalar(objective, bounds=(0.05, 20.0), method="bounded")
    if not result.success:
        raise RuntimeError("temperature optimization failed")
    return float(result.x)
