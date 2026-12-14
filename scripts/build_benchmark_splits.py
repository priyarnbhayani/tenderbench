from __future__ import annotations
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
ann = ROOT / 'data' / 'annotations'
def difficulty(question: str, risk_weight: int, answerability: str) -> str:
    q = str(question).lower()
    if answerability != 'answerable' or any(x in q for x in ['contradict','conflict','uncertain']):
        return 'hard'
    if risk_weight >= 5 or any(x in q for x in ['deadline','eligibility','criteria','evaluation','validity','clarification']):
        return 'hard'
    if risk_weight >= 3:
        return 'medium'
    return 'easy'
def main():
    qg = pd.read_csv(ann / 'questions_gold.csv')
    out = qg[['qid','filename','question','answerability','risk_weight','expected_clause','route_label']].copy()
    out['difficulty'] = [difficulty(q, int(r), a) for q, r, a in zip(out['question'], out['risk_weight'], out['answerability'])]
    out['risk_bucket'] = pd.cut(out['risk_weight'], bins=[0,2,4,5], labels=['low','medium','high'], include_lowest=True)
    out.to_csv(ann / 'benchmark_splits.csv', index=False)
    print(out.head())
if __name__ == '__main__':
    main()
