from __future__ import annotations
from typing import Iterable


def risk_weighted_recall(successes: Iterable[int], weights: Iterable[int]) -> float:
    successes = list(successes)
    weights = list(weights)
    if not weights or sum(weights) == 0:
        return 0.0
    return float(sum(int(s) * w for s, w in zip(successes, weights)) / sum(weights))


def average_compute_units(units: Iterable[float]) -> float:
    units = list(units)
    return float(sum(units) / max(len(units), 1))
