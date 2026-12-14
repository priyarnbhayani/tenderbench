from __future__ import annotations
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data' / 'raw' / 'manifests' / 'real_world_procurement_manifest.csv'
OUT_DIR = ROOT / 'data' / 'raw' / 'notice_pages'
OUT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {'User-Agent': 'TenderBenchThesisBot/1.0 (+research use)'}

def safe_name(text: str) -> str:
    return ''.join(c.lower() if c.isalnum() else '_' for c in text)[:80].strip('_')

def main(limit: int = 20):
    df = pd.read_csv(MANIFEST).head(limit)
    saved = 0
    for idx, row in df.iterrows():
        try:
            resp = requests.get(row['official_url'], headers=HEADERS, timeout=30)
            resp.raise_for_status()
            fname = f"{idx:03d}_{safe_name(row['title'])}.html"
            (OUT_DIR / fname).write_text(resp.text, encoding='utf-8')
            saved += 1
            print('saved', fname)
        except Exception as exc:
            print('failed', row['official_url'], exc)
    print(f'Saved {saved} notice pages to {OUT_DIR}')

if __name__ == '__main__':
    main()
