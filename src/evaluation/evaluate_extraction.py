from __future__ import annotations
from typing import Dict, Any


def evaluate_extraction(predicted: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, float]:
    keys = sorted(set(predicted) | set(gold))
    exact = 0
    total = len(keys)
    for k in keys:
        p = str(predicted.get(k, "")).strip().lower()
        g = str(gold.get(k, "")).strip().lower()
        if p == g and g != "":
            exact += 1
    return {"field_exact_match_accuracy": exact / max(total, 1)}
