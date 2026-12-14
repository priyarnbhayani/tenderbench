from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import math

import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
except Exception:  # pragma: no cover - optional dependency path
    AutoTokenizer = None
    AutoModelForSequenceClassification = None
    TrainingArguments = None
    Trainer = None
    torch = None


class PairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 384):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        enc = self.tokenizer(str(row['query']), str(row['text']), truncation=True, max_length=self.max_length, padding='max_length', return_tensors='pt')
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item['labels'] = torch.tensor(float(row['label']), dtype=torch.float32)
        return item


@dataclass
class TransformerTrainingResult:
    train_rows: int
    val_rows: int
    test_rows: int
    model_name: str
    save_dir: str


def dependency_guard() -> None:
    if AutoTokenizer is None or AutoModelForSequenceClassification is None:
        raise ImportError('transformers/torch training dependencies are not installed. Install requirements.txt before running transformer reranker fine-tuning.')


def split_df(df: pd.DataFrame):
    groups = list(df['split_group'].fillna(df['qid']).unique())
    n = len(groups)
    train = set(groups[: max(1, math.floor(0.7 * n))])
    val = set(groups[max(1, math.floor(0.7 * n)): max(2, math.floor(0.85 * n))])
    test = set(groups[max(2, math.floor(0.85 * n)):])
    base = df['split_group'].fillna(df['qid'])
    return df[base.isin(train)].reset_index(drop=True), df[base.isin(val)].reset_index(drop=True), df[base.isin(test)].reset_index(drop=True)


def train_transformer_reranker(df: pd.DataFrame, model_name: str, save_dir: str | Path, max_length: int = 384, epochs: int = 2, train_batch_size: int = 8, eval_batch_size: int = 16, learning_rate: float = 2e-5) -> TransformerTrainingResult:
    dependency_guard()
    train_df, val_df, test_df = split_df(df)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1, problem_type='regression')
    train_ds = PairDataset(train_df, tokenizer, max_length=max_length)
    val_ds = PairDataset(val_df, tokenizer, max_length=max_length)
    args = TrainingArguments(output_dir=str(save_dir), per_device_train_batch_size=train_batch_size, per_device_eval_batch_size=eval_batch_size, learning_rate=learning_rate, num_train_epochs=epochs, evaluation_strategy='epoch', save_strategy='epoch', logging_strategy='steps', logging_steps=50, load_best_model_at_end=True, metric_for_best_model='eval_loss', report_to=[], save_total_limit=2)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds)
    trainer.train()
    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    report = TransformerTrainingResult(train_rows=len(train_df), val_rows=len(val_df), test_rows=len(test_df), model_name=model_name, save_dir=str(save_dir))
    Path(save_dir, 'training_summary.json').write_text(json.dumps(report.__dict__, indent=2), encoding='utf-8')
    return report
