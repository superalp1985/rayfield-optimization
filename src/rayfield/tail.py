from __future__ import annotations

import math
from typing import Any

import numpy as np


def hit_probability(p_single: float, attempts: int) -> float:
    """Probability of at least one hit under independent attempts."""
    if not 0.0 <= p_single <= 1.0:
        raise ValueError("p_single must be in [0, 1]")
    if attempts < 0:
        raise ValueError("attempts must be nonnegative")
    return float(1.0 - (1.0 - p_single) ** attempts)


def attempts_for_hit_confidence(p_single: float, confidence: float) -> int:
    """Minimum independent attempts for hit probability >= confidence."""
    if p_single <= 0.0:
        return 10**18
    if p_single >= 1.0:
        return 1
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    return int(math.ceil(math.log1p(-confidence) / math.log1p(-p_single)))


def gain_tail_statistics(
    gains: np.ndarray, thresholds: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
) -> dict[str, Any]:
    """Empirical rare-hit statistics for gain = control_cost - policy_cost."""
    gains = np.asarray(gains, dtype=float)
    by_threshold: dict[str, Any] = {}
    for threshold in thresholds:
        hits = gains >= threshold
        count = int(np.sum(hits))
        hit_values = gains[hits]
        by_threshold[f"{threshold:g}"] = {
            "threshold": float(threshold),
            "hits": count,
            "hit_rate": float(count / len(gains)),
            "conditional_mean_gain": float(np.mean(hit_values)) if count else None,
            "conditional_median_gain": float(np.median(hit_values)) if count else None,
        }
    positive = gains[gains > 0.0]
    negative = gains[gains < 0.0]
    return {
        "n": int(len(gains)),
        "mean_gain": float(np.mean(gains)),
        "median_gain": float(np.median(gains)),
        "p05_gain": float(np.quantile(gains, 0.05)),
        "p95_gain": float(np.quantile(gains, 0.95)),
        "max_gain": float(np.max(gains)),
        "min_gain": float(np.min(gains)),
        "positive_count": int(len(positive)),
        "positive_rate": float(len(positive) / len(gains)),
        "conditional_positive_mean": float(np.mean(positive)) if len(positive) else None,
        "negative_count": int(len(negative)),
        "negative_rate": float(len(negative) / len(gains)),
        "conditional_negative_mean": float(np.mean(negative)) if len(negative) else None,
        "by_threshold": by_threshold,
    }
