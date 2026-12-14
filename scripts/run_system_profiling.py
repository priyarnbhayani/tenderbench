from __future__ import annotations
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
def main():
    for name in ['route_latency_profile.csv', 'cache_metrics.csv', 'load_test_results.csv', 'fallback_behavior_table.csv']:
        path = RESULTS / name
        if path.exists():
            print(f"\n== {name} ==")
            print(pd.read_csv(path))
if __name__ == '__main__':
    main()
