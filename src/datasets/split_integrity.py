"""Split validation and immutable dataset fingerprint utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split


def text_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(frame: pd.DataFrame) -> str:
    payload = frame.to_json(orient="records", force_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def duplicate_text_count(frame: pd.DataFrame) -> int:
    return int(frame["text"].duplicated().sum())


def exact_overlap(train_texts: Iterable[str], test_texts: Iterable[str]) -> int:
    train = {str(value) for value in train_texts}
    return sum(str(value) in train for value in test_texts)


def stratified_partition(
    frame: pd.DataFrame,
    calibration_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be between zero and one")
    if not {"text", "label"} <= set(frame.columns):
        raise ValueError("frame must contain text and label")
    counts = frame["label"].value_counts()
    if counts.min() < 2:
        raise ValueError("each class needs at least two examples")
    remainder, calibration = train_test_split(
        frame,
        test_size=calibration_fraction,
        random_state=seed,
        stratify=frame["label"].astype(str),
    )
    return remainder.reset_index(drop=True), calibration.reset_index(drop=True)
