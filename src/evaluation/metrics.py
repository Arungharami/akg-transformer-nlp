"""Classification and calibration metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def multiclass_brier(y_true, probabilities, class_labels) -> float:
    true = np.asarray(y_true)
    labels = list(class_labels)
    target = np.zeros_like(probabilities, dtype=float)
    for row, label in enumerate(true):
        target[row, labels.index(label)] = 1.0
    return float(np.mean(np.sum((probabilities - target) ** 2, axis=1)))


def calibration_metrics(y_true, probabilities, class_labels, n_bins: int = 15) -> dict[str, float]:
    probabilities = np.asarray(probabilities)
    labels = list(class_labels)
    true = np.asarray(y_true)
    if probabilities.shape[1] != len(labels):
        raise ValueError("probability columns must match class_labels")
    predicted = probabilities.argmax(axis=1)
    predicted_labels = np.asarray([labels[index] for index in predicted])
    confidence = probabilities.max(axis=1)
    correct = predicted_labels == true
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    integer_true = np.asarray([labels.index(label) for label in true])
    nll = float(log_loss(integer_true, probabilities, labels=list(range(len(labels)))))
    brier = multiclass_brier(true, probabilities, labels)
    entropy = float(np.mean(-np.sum(np.where(probabilities > 0, probabilities * np.log(probabilities), 0.0), axis=1)))
    return {"ece": float(ece), "negative_log_likelihood": nll, "brier": brier, "mean_predictive_entropy": entropy}


def confusion(y_true, y_pred, class_labels) -> list[list[int]]:
    return confusion_matrix(y_true, y_pred, labels=class_labels).tolist()
