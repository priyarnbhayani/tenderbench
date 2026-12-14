from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pathlib import Path
import json
import pandas as pd
from src.training.clause_classifier import (
    fit_best_model,
    save_model,
    write_report,
)

PREFERRED = ROOT / 'data' / 'processed' / 'labeled_chunks_expanded.csv'
FALLBACK = ROOT / 'data' / 'processed' / 'labeled_chunks_seed.csv'
DATA = PREFERRED if PREFERRED.exists() else FALLBACK
MODELS_DIR = ROOT / 'models'


def main():
    df = pd.read_csv(DATA)

    outputs = {}
    for label_mode, model_filename, report_filename in [
        ('clause_label', 'clause_classifier_fine.joblib', 'clause_classifier_fine_report.json'),
        ('merged_label', 'clause_classifier_merged.joblib', 'clause_classifier_merged_report.json'),
        ('route_label', 'route_classifier.joblib', 'route_classifier_report.json'),
    ]:
        best_name, model, comparisons = fit_best_model(df, label_col=label_mode)
        save_model(model, MODELS_DIR / model_filename)
        best_report = dict(comparisons[0])
        best_report['candidate_models'] = [dict(x) for x in comparisons]
        best_report['best_model_name'] = best_name
        write_report(best_report, MODELS_DIR / report_filename)
        outputs[label_mode] = {
            'saved_model': str(MODELS_DIR / model_filename),
            'saved_report': str(MODELS_DIR / report_filename),
            'best_model': best_name,
            'accuracy': best_report['accuracy'],
            'macro_f1': best_report['macro_f1'],
        }

    print(json.dumps(outputs, indent=2))


if __name__ == '__main__':
    main()
