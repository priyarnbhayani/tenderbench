from __future__ import annotations
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data' / 'raw' / 'manifests' / 'real_world_procurement_manifest.csv'
OUT_DIR = ROOT / 'data' / 'processed'
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(MANIFEST)
    df['procurement_taxonomy_hint'] = df['document_family'].map({
        'request for proposal': 'rfp_instructions',
        'competition notice': 'tender_notice',
        'tender notice': 'tender_notice',
        'framework': 'pricing_commercial_terms',
        'ATM notice': 'procurement_notice',
    }).fillna('procurement_notice')
    df['manual_review_priority'] = pd.cut(range(len(df)), bins=[-1, 24, 49, len(df)], labels=['high','medium','low']).astype(str)
    out_csv = OUT_DIR / 'realworld_seed_manifest_enriched.csv'
    df.to_csv(out_csv, index=False)
    summary = {
        'rows': int(len(df)),
        'source_counts': df['source_portal'].value_counts().to_dict(),
        'document_family_counts': df['document_family'].value_counts().to_dict(),
    }
    (OUT_DIR / 'realworld_seed_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Wrote {out_csv}')
    print(summary)

if __name__ == '__main__':
    main()
