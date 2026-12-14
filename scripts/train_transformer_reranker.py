from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from src.utils.io import load_yaml
from src.training.transformer_reranker import train_transformer_reranker

CFG = load_yaml(ROOT / 'configs' / 'transformer_reranker.yaml')
DATA = ROOT / 'data' / 'annotations' / 'relevance_pairs.csv'


def main():
    df = pd.read_csv(DATA)
    result = train_transformer_reranker(df=df, model_name=CFG['model_name'], save_dir=ROOT / CFG['save_dir'], max_length=int(CFG.get('max_length', 384)), epochs=int(CFG.get('epochs', 2)), train_batch_size=int(CFG.get('train_batch_size', 8)), eval_batch_size=int(CFG.get('eval_batch_size', 16)), learning_rate=float(CFG.get('learning_rate', 2e-5)))
    print(result)


if __name__ == '__main__':
    main()
