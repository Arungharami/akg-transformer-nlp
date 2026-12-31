"""CPU/GPU hardware fingerprint and lightweight timing helper."""

from __future__ import annotations

import platform
import time
from typing import Callable

import psutil
import torch


def environment_metadata() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": psutil.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total,
        "pytorch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def benchmark_callable(function: Callable[[], object], warmup: int = 3, repetitions: int = 10) -> dict[str, float]:
    if warmup < 0 or repetitions < 1:
        raise ValueError("warmup and repetitions must be nonnegative and positive")
    for _ in range(warmup):
        function()
    durations = []
    for _ in range(repetitions):
        start = time.perf_counter()
        function()
        durations.append(time.perf_counter() - start)
    ordered = sorted(durations)
    return {
        "mean_seconds": sum(durations) / len(durations),
        "median_seconds": ordered[len(ordered) // 2],
        "p95_seconds": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "p99_seconds": ordered[min(len(ordered) - 1, int(0.99 * len(ordered)))],
    }
