from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
bench = pd.read_csv(ROOT / 'results' / 'benchmark_detailed_results.csv')
config = json.loads((ROOT / 'configs' / 'procurement_taxonomy_v2.json').read_text(encoding='utf-8'))
mapdict = config['label_mapping']
bench['taxonomy_group'] = bench['expected_clause'].map(mapdict).fillna('other')
out = bench.groupby('taxonomy_group').agg(support=('question','size'), static_hit_at_3=('static_hit_at_3','mean'), reranked_hit_at_3=('reranked_hit_at_3','mean'), adaptive_hit_at_3=('adaptive_hit_at_3','mean')).reset_index()
out.to_csv(ROOT / 'results' / 'per_taxonomy_group_metrics.csv', index=False)
print(out)
if __name__ == '__main__':
    main()
