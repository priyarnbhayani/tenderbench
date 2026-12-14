from __future__ import annotations
from typing import List, Dict


def precision_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    retrieved_k = retrieved_ids[:k]
    hits = sum(1 for rid in retrieved_k if rid in gold_ids)
    return hits / max(k, 1)


def recall_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    retrieved_k = retrieved_ids[:k]
    hits = sum(1 for rid in retrieved_k if rid in gold_ids)
    return hits / max(len(gold_ids), 1)


def hit_rate_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    return 1.0 if any(rid in gold_ids for rid in retrieved_ids[:k]) else 0.0


def evaluate_retrieval_cases(cases: List[Dict], predictions: Dict[str, List[str]], k: int = 5) -> Dict[str, float]:
    p_vals, r_vals, h_vals = [], [], []
    for case in cases:
        qid = case["query_id"]
        gold = case["relevant_chunk_ids"]
        pred = predictions.get(qid, [])
        p_vals.append(precision_at_k(pred, gold, k))
        r_vals.append(recall_at_k(pred, gold, k))
        h_vals.append(hit_rate_at_k(pred, gold, k))
    return {
        "precision_at_k": sum(p_vals) / max(len(p_vals), 1),
        "recall_at_k": sum(r_vals) / max(len(r_vals), 1),
        "hit_rate_at_k": sum(h_vals) / max(len(h_vals), 1),
    }
