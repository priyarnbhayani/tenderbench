from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

OUT = ROOT / 'data' / 'review'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    qdf = pd.read_csv(ROOT / 'data' / 'annotations' / 'questions_gold.csv')
    pairs = pd.read_csv(ROOT / 'data' / 'annotations' / 'relevance_pairs.csv')
    failures = pd.read_csv(ROOT / 'results' / 'thesis_failure_examples.csv') if (ROOT / 'results' / 'thesis_failure_examples.csv').exists() else pd.DataFrame()

    q_sample = qdf.sample(min(len(qdf), 120), random_state=42)
    p_sample = pairs.groupby('qid', group_keys=False).head(8).sample(min(len(pairs), 500), random_state=42)
    q_sample.assign(review_status='todo', reviewer='', notes='').to_csv(OUT / 'questions_manual_review.csv', index=False)
    p_sample.assign(review_status='todo', reviewer='', notes='').to_csv(OUT / 'relevance_pairs_manual_review.csv', index=False)
    if not failures.empty:
        failures.assign(error_taxonomy='', reviewer='', notes='').to_csv(OUT / 'failure_case_review.csv', index=False)
    taxonomy = pd.DataFrame([
        {'taxonomy': 'wrong_evidence', 'definition': 'retriever surfaced non-supporting chunk'},
        {'taxonomy': 'partial_evidence', 'definition': 'support exists but retrieved context is incomplete'},
        {'taxonomy': 'contradictory_evidence', 'definition': 'evidence items disagree on a key field'},
        {'taxonomy': 'missing_evidence', 'definition': 'gold evidence not found in top-k'},
        {'taxonomy': 'route_miss', 'definition': 'adaptive serving policy selected an unsuitable path'},
        {'taxonomy': 'extraction_miss', 'definition': 'structured field extraction missed the value'},
    ])
    taxonomy.to_csv(OUT / 'error_taxonomy_reference.csv', index=False)
    print(f'Wrote manual review pack to {OUT}')


if __name__ == '__main__':
    main()
