"""Deterministic label-preserving text perturbations."""

from __future__ import annotations

import random
import re
from typing import Iterable


SEVERITIES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)


def _choose_indices(length: int, severity: float, rng: random.Random) -> list[int]:
    count = int(round(length * severity))
    if count <= 0:
        return []
    return sorted(rng.sample(range(length), k=min(count, length)))


def character_substitution(text: str, severity: float, seed: int) -> tuple[str, float]:
    rng = random.Random(seed)
    chars = list(text)
    indices = _choose_indices(len(chars), severity, rng)
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    for index in indices:
        if chars[index].isalpha():
            replacement = rng.choice(alphabet)
            chars[index] = replacement.upper() if chars[index].isupper() else replacement
    changed = sum(a != b for a, b in zip(text, "".join(chars)))
    return "".join(chars), changed / max(len(text), 1)


def character_deletion(text: str, severity: float, seed: int) -> tuple[str, float]:
    rng = random.Random(seed)
    chars = list(text)
    indices = set(_choose_indices(len(chars), severity, rng))
    output = "".join(char for index, char in enumerate(chars) if index not in indices)
    return output, len(indices) / max(len(text), 1)


def adjacent_swap(text: str, severity: float, seed: int) -> tuple[str, float]:
    rng = random.Random(seed)
    chars = list(text)
    count = int(round(len(chars) * severity))
    swaps = 0
    for _ in range(count):
        if len(chars) < 2:
            break
        index = rng.randrange(len(chars) - 1)
        if chars[index].isalnum() and chars[index + 1].isalnum():
            chars[index], chars[index + 1] = chars[index + 1], chars[index]
            swaps += 1
    return "".join(chars), swaps / max(len(text), 1)


def format_capitalize(text: str, severity: float, seed: int) -> tuple[str, float]:
    del seed
    if severity <= 0:
        return text, 0.0
    count = int(round(len(text) * severity))
    changed = text[:count].upper() + text[count:]
    return changed, count / max(len(text), 1)


def whitespace(text: str, severity: float, seed: int) -> tuple[str, float]:
    rng = random.Random(seed)
    count = int(round(len(text) * severity))
    output = list(text)
    indices = [index for index, char in enumerate(output) if char == " "]
    rng.shuffle(indices)
    for index in indices[:count]:
        output[index] = "  "
    return "".join(output), len(indices[:count]) / max(len(text), 1)


def truncation(text: str, severity: float, seed: int) -> tuple[str, float]:
    del seed
    if not text or severity <= 0:
        return text, 0.0
    keep = max(1, int(round(len(text) * (1.0 - severity))))
    return text[:keep], (len(text) - keep) / len(text)


PERTURBATIONS = {
    "character_substitution": character_substitution,
    "character_deletion": character_deletion,
    "adjacent_swap": adjacent_swap,
    "capitalization": format_capitalize,
    "extra_whitespace": whitespace,
    "truncation": truncation,
}


def perturb(text: str, perturbation: str, severity: float, seed: int) -> tuple[str, float]:
    if perturbation not in PERTURBATIONS:
        raise ValueError(f"unknown perturbation: {perturbation}")
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {SEVERITIES}")
    return PERTURBATIONS[perturbation](text, severity, seed)
