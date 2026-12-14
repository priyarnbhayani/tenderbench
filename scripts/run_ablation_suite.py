from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
from scripts.run_full_evaluation import evaluate

RESULTS = ROOT / 'results'
FIGS = RESULTS / 'figures'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark-size', type=int, default=120)
    parser.add_argument('--corpus-mode', choices=['full_repo', 'pdf_only'], default='full_repo')
    parser.add_argument('--max-docs', type=int, default=None)
    args = parser.parse_args()

    evaluate(benchmark_size=args.benchmark_size, corpus_mode=args.corpus_mode, max_docs=args.max_docs)
    win_df = pd.read_csv(RESULTS / 'presentation_win_table.csv')

    ablation = win_df[['system', 'recall_at_3', 'risk_weighted_recall_at_3', 'mrr_at_5', 'grounded_answer_rate', 'abstention_rate', 'risky_answer_rate']].copy()
    ablation = ablation.rename(columns={'system': 'system_name', 'mrr_at_5': 'retrieval_mrr', 'grounded_answer_rate': 'mean_evidence_score'})
    ablation.to_csv(RESULTS / 'ablation_summary.csv', index=False)

    calib = win_df[['system', 'grounded_answer_rate', 'abstention_rate']].copy()
    calib['coverage'] = 1.0 - calib['abstention_rate']
    calib = calib.rename(columns={'system': 'bucket', 'grounded_answer_rate': 'empirical_accuracy', 'coverage': 'mean_score'})
    calib[['bucket', 'mean_score', 'empirical_accuracy']].to_csv(RESULTS / 'calibration_table.csv', index=False)

    FIGS.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(9, 4.5))
    ax = fig.add_subplot(111)
    win_df.set_index('system')[['recall_at_3', 'risk_weighted_recall_at_3', 'mrr_at_5']].plot(kind='bar', ax=ax, rot=15)
    ax.set_title('Ablation summary for presentation modes')
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(FIGS / 'ablation_summary.png', dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(6, 4))
    ax = fig.add_subplot(111)
    calib.plot(x='mean_score', y='empirical_accuracy', kind='line', marker='o', ax=ax)
    ax.plot([0, 1], [0, 1], linestyle='--')
    ax.set_xlabel('Coverage proxy')
    ax.set_ylabel('Grounded answer rate')
    ax.set_title('Coverage vs grounded answer rate')
    fig.tight_layout()
    fig.savefig(FIGS / 'evidence_score_calibration.png', dpi=180)
    plt.close(fig)

    (RESULTS / 'ablation_manifest.json').write_text(json.dumps({'benchmark_size': int(args.benchmark_size), 'modes': win_df['system'].tolist()}, indent=2), encoding='utf-8')
    print(ablation.to_string(index=False))


if __name__ == '__main__':
    main()
