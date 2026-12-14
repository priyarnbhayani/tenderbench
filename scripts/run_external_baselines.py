from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
def main():
    table = pd.read_csv(RESULTS / 'baseline_comparison_table.csv')
    summary = json.loads((RESULTS / 'external_baseline_summary.json').read_text(encoding='utf-8'))
    print(table)
    print(json.dumps(summary, indent=2))
if __name__ == '__main__':
    main()
