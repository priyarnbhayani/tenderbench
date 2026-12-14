from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pathlib import Path
import json
import pandas as pd

from src.training.reranker import TenderReranker, save_reranker, write_reranker_report

DATA = ROOT / 'data' / 'processed' / 'reranker_pairs.csv'
MODELS_DIR = ROOT / 'models'
RESULTS_DIR = ROOT / 'results'


def main():
    df = pd.read_csv(DATA)
    model = TenderReranker.create()
    cv_report = model.evaluate_cv(df)
    model.fit(df)
    save_reranker(model, MODELS_DIR / 'reranker_model.joblib')
    write_reranker_report(cv_report, MODELS_DIR / 'reranker_report.json')
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / 'reranker_metrics.json').write_text(json.dumps(cv_report, indent=2), encoding='utf-8')
    print(json.dumps(cv_report, indent=2))


if __name__ == '__main__':
    main()