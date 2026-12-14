from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def main():
    win_path = RESULTS / 'presentation_win_table.csv'
    if not win_path.exists():
        raise FileNotFoundError('Run scripts/run_full_evaluation.py first to create presentation_win_table.csv')
    win_df = pd.read_csv(win_path)
    row = win_df[win_df['system'] == 'Hybrid + reranker + abstention']
    if row.empty:
        row = win_df.sort_values(['risky_answer_rate', 'grounded_answer_rate'], ascending=[True, False]).head(1)
    row = row.iloc[0]
    trust_df = pd.DataFrame([
        {'metric': 'abstention_rate', 'value': float(row['abstention_rate']), 'note': 'lower is better when recall remains strong'},
        {'metric': 'grounded_answer_rate', 'value': float(row['grounded_answer_rate']), 'note': 'citation-grounded answer proxy'},
        {'metric': 'risky_answer_rate', 'value': float(row['risky_answer_rate']), 'note': 'answered without grounded supporting citation'},
        {'metric': 'contradiction_flag_usefulness_proxy', 'value': float(row['contradiction_flag_usefulness_proxy']) if pd.notna(row['contradiction_flag_usefulness_proxy']) else None, 'note': 'flagged cases that ended in abstention or non-grounded output'},
        {'metric': 'manual_review_escalation_rate', 'value': float(max(row['abstention_rate'], row.get('risky_answer_rate', 0))), 'note': 'cases safest to escalate for manual review'},
    ])
    trust_df.to_csv(RESULTS / 'trust_evaluation.csv', index=False)
    summary = {'status': 'presentation_ready', 'selected_system': row['system'], 'metrics': trust_df.to_dict(orient='records')}
    (RESULTS / 'trust_evaluation_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(trust_df)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
