from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pathlib import Path
import json
import pandas as pd

from src.training.clause_classifier import fit_best_model, save_model, write_report
from src.training.field_detectors import fit_detector, save_detector, write_detector_report

DATA = (ROOT / 'data' / 'annotations' / 'chunk_labels.csv') if (ROOT / 'data' / 'annotations' / 'chunk_labels.csv').exists() else (ROOT / 'data' / 'processed' / 'labeled_chunks_expanded.csv')
MODELS_DIR = ROOT / 'models'
RESULTS_DIR = ROOT / 'results'

TARGET_FIELDS = [
    'contains_deadline',
    'contains_portal_or_email',
    'contains_evaluation',
    'contains_eligibility',
    'contains_value_or_duration',
]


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
            'best_model': best_name,
            'accuracy': best_report['accuracy'],
            'macro_f1': best_report['macro_f1'],
        }

    field_summaries = []
    for field in TARGET_FIELDS:
        model, report = fit_detector(df, text_col='text', target_col=field)
        save_detector(model, MODELS_DIR / f'{field}_detector.joblib')
        write_detector_report(report, MODELS_DIR / f'{field}_detector_report.json')
        field_summaries.append({
            'field': field,
            'accuracy': report['accuracy'],
            'f1': report['f1'],
            'precision': report['precision'],
            'recall': report['recall'],
            'sample_count': report['sample_count'],
        })

    field_df = pd.DataFrame(field_summaries)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    field_df.to_csv(RESULTS_DIR / 'field_detector_summary.csv', index=False)

    print(json.dumps({'classification_models': outputs, 'field_detectors': field_summaries}, indent=2))


if __name__ == '__main__':
    main()