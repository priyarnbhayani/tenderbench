from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import pandas as pd
from src.training.neural_reranker import train_and_evaluate

DATA = ROOT / 'data' / 'annotations' / 'relevance_pairs.csv'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    report = train_and_evaluate(
        df=df,
        model_path=MODELS / 'neural_reranker.pt',
        report_path=MODELS / 'neural_reranker_report.json',
        device='cpu',
    )
    report['note'] = 'Full expanded relevance-pair training path. Uses the repo-wide expanded corpus annotations rather than the old 400-row subsample.'
    (MODELS / 'neural_reranker_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (RESULTS / 'neural_reranker_metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['test_metrics'], indent=2))


if __name__ == '__main__':
    main()
