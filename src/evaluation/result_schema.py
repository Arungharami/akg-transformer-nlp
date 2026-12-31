"""Validation helpers for machine-readable experiment records."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


REQUIRED_FIELDS = {
    "schema_version",
    "experiment_id",
    "provenance",
    "status",
    "dataset",
    "model",
    "metrics",
}


def validate_result(record: dict[str, Any]) -> None:
    missing = REQUIRED_FIELDS - set(record)
    if missing:
        raise ValueError(f"missing result fields: {sorted(missing)}")
    if record["status"] not in {"planned", "running", "completed", "validated", "synthetic"}:
        raise ValueError("invalid result status")
    if not isinstance(record["metrics"], dict):
        raise TypeError("metrics must be a mapping")


def base_record(
    experiment_id: str,
    status: str,
    dataset: str,
    model: str,
    metrics: dict[str, float],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    record = {
        "schema_version": "1.0",
        "experiment_id": experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provenance": provenance,
        "status": status,
        "dataset": dataset,
        "model": model,
        "metrics": metrics,
    }
    validate_result(record)
    return record
