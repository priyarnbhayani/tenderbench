from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import pandas as pd


@dataclass
class AblationRow:
    system_name: str
    retrieval_recall_at_3: float
    retrieval_mrr: float
    risk_weighted_recall_at_3: float
    abstention_rate: float
    mean_evidence_score: float


def build_ablation_table(rows: Iterable[dict]) -> pd.DataFrame:
    df = pd.DataFrame(list(rows))
    ordered = ['system_name', 'retrieval_recall_at_3', 'retrieval_mrr', 'risk_weighted_recall_at_3', 'abstention_rate', 'mean_evidence_score']
    return df[ordered].sort_values('risk_weighted_recall_at_3', ascending=False).reset_index(drop=True)
