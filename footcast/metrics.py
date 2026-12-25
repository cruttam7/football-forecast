"""Scoring probability forecasts. Lower is better for every score here."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Ints = NDArray[np.int64]


def log_loss(probs: Array, outcomes: Ints) -> Array:
    """Per-match penalty: huge when a confident forecast is wrong."""
    return np.asarray(-np.log(np.clip(probs[np.arange(len(outcomes)), outcomes], 1e-12, 1)))


def rps(probs: Array, outcomes: Ints) -> Array:
    """Ranked probability score. Knows a draw is 'closer' to a win than a loss is."""
    actual = np.eye(3)[outcomes]
    gap = np.cumsum(probs, axis=1) - np.cumsum(actual, axis=1)
    return np.asarray((gap[:, :2] ** 2).sum(axis=1) / 2)


def accuracy(probs: Array, outcomes: Ints) -> float:
    return float((probs.argmax(axis=1) == outcomes).mean())


def calibration(probs: Array, outcomes: Ints, bins: int = 10) -> list[tuple[float, float, int]]:
    """(mean forecast, how often it happened, count) for each probability bin."""
    forecast = probs.ravel()
    happened = np.eye(3)[outcomes].ravel()
    which = np.minimum((forecast * bins).astype(int), bins - 1)
    return [
        (
            float(forecast[which == b].mean()),
            float(happened[which == b].mean()),
            int((which == b).sum()),
        )
        for b in range(bins)
        if (which == b).any()
    ]


def calibration_error(probs: Array, outcomes: Ints, bins: int = 10) -> float:
    rows = calibration(probs, outcomes, bins)
    total = sum(n for _, _, n in rows)
    return sum(n * abs(f - h) for f, h, n in rows) / total


def paired_bootstrap(
    a: Array, b: Array, seed: int = 0, rounds: int = 5000
) -> tuple[float, float, float]:
    """Mean of ``a - b`` with a 95% interval, resampling matches.

    If the interval is wholly below zero, ``a`` really is the better forecaster.
    """
    diff = a - b
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(rounds)])
    low, high = np.quantile(means, [0.025, 0.975])
    return float(diff.mean()), float(low), float(high)
