from __future__ import annotations
import numpy as np
import pandas as pd


def calibration_table(scores, correct, bins: int = 10) -> pd.DataFrame:
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (scores >= lo) & (scores < hi if i < bins - 1 else scores <= hi)
        if not mask.any():
            rows.append({'bin': i, 'score_low': lo, 'score_high': hi, 'count': 0, 'mean_score': None, 'empirical_accuracy': None, 'gap': None})
            continue
        mean_score = float(scores[mask].mean())
        emp_acc = float(correct[mask].mean())
        rows.append({'bin': i, 'score_low': lo, 'score_high': hi, 'count': int(mask.sum()), 'mean_score': mean_score, 'empirical_accuracy': emp_acc, 'gap': abs(mean_score - emp_acc)})
    return pd.DataFrame(rows)
