from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import random
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def lexical_features(query: str, text: str) -> list[float]:
    q_tokens = tokenize(query)
    t_tokens = tokenize(text)
    q_set = set(q_tokens)
    t_set = set(t_tokens)
    overlap = len(q_set & t_set)
    union = len(q_set | t_set) or 1
    return [
        float(len(q_tokens)),
        float(len(t_tokens)),
        float(overlap),
        float(overlap / max(len(q_set), 1)),
        float(overlap / max(len(t_set), 1)),
        float(overlap / union),
        float(any(term in text.lower() for term in ['award criteria', 'weighting', 'quality', 'price']) and 'criteria' in query.lower()),
        float(any(term in text.lower() for term in ['deadline', 'closing date', 'submission date']) and any(term in query.lower() for term in ['deadline', 'closing date', 'submit'])),
        float(any(term in text.lower() for term in ['email', 'portal', 'electronically', 'https://']) and any(term in query.lower() for term in ['portal', 'submit', 'email', 'where'])),
        float(any(term in text.lower() for term in ['eligibility', 'conditions of participation', 'technical ability', 'financial']) and any(term in query.lower() for term in ['eligibility', 'participation', 'qualification', 'compliance'])),
        float(any(ch.isdigit() for ch in text)),
    ]


class PairDataset(Dataset):
    def __init__(self, rows: list[dict], vocab: dict[str, int], max_q_len: int = 24, max_t_len: int = 96):
        self.rows = rows
        self.vocab = vocab
        self.max_q_len = max_q_len
        self.max_t_len = max_t_len

    def encode(self, text: str, max_len: int):
        ids = [self.vocab.get(tok, 1) for tok in tokenize(text)[:max_len]]
        if not ids:
            ids = [0]
        arr = np.zeros(max_len, dtype=np.int64)
        mask = np.zeros(max_len, dtype=np.float32)
        arr[:len(ids)] = ids
        mask[:len(ids)] = 1.0
        return arr, mask

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        q_ids, q_mask = self.encode(row['query'], self.max_q_len)
        t_ids, t_mask = self.encode(row['text'], self.max_t_len)
        feats = np.asarray(lexical_features(row['query'], row['text']), dtype=np.float32)
        y = np.float32(row['label'])
        return {
            'q_ids': torch.tensor(q_ids, dtype=torch.long),
            'q_mask': torch.tensor(q_mask, dtype=torch.float32),
            't_ids': torch.tensor(t_ids, dtype=torch.long),
            't_mask': torch.tensor(t_mask, dtype=torch.float32),
            'features': torch.tensor(feats, dtype=torch.float32),
            'label': torch.tensor(y, dtype=torch.float32),
        }


class PairEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden_dim: int = 64, feature_dim: int = 11):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 4 + feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def pooled(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(ids)
        masked = emb * mask.unsqueeze(-1)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return masked.sum(dim=1) / denom

    def forward(self, q_ids, q_mask, t_ids, t_mask, features):
        q = self.pooled(q_ids, q_mask)
        t = self.pooled(t_ids, t_mask)
        pair = torch.cat([q, t, torch.abs(q - t), q * t, features], dim=1)
        return self.mlp(pair).squeeze(1)


@dataclass
class NeuralTenderReranker:
    vocab: dict[str, int]
    model: PairEncoder
    device: str = 'cpu'
    max_q_len: int = 24
    max_t_len: int = 96

    @classmethod
    def create(cls, vocab: dict[str, int], device: str = 'cpu'):
        model = PairEncoder(vocab_size=len(vocab))
        return cls(vocab=vocab, model=model.to(device), device=device)

    @staticmethod
    def build_vocab(df: pd.DataFrame, max_vocab: int = 4000) -> dict[str, int]:
        counter = Counter()
        for text in pd.concat([df['query'].fillna(''), df['text'].fillna('')], axis=0).tolist():
            counter.update(tokenize(text))
        vocab = {'<pad>': 0, '<unk>': 1}
        for tok, _ in counter.most_common(max_vocab - 2):
            vocab[tok] = len(vocab)
        return vocab

    def _make_loader(self, rows: list[dict], batch_size: int = 32, shuffle: bool = False):
        ds = PairDataset(rows, self.vocab, self.max_q_len, self.max_t_len)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None, epochs: int = 2, batch_size: int = 32, lr: float = 2e-3):
        train_rows = train_df[['query', 'text', 'label']].to_dict('records')
        train_loader = self._make_loader(train_rows, batch_size=batch_size, shuffle=True)
        val_loader = self._make_loader(val_df[['query', 'text', 'label']].to_dict('records'), batch_size=batch_size) if val_df is not None and len(val_df) else None
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()
        best_state = None
        best_ap = -1.0
        history = []
        for epoch in range(1, epochs + 1):
            self.model.train()
            losses = []
            for batch in train_loader:
                opt.zero_grad()
                logits = self.model(batch['q_ids'].to(self.device), batch['q_mask'].to(self.device), batch['t_ids'].to(self.device), batch['t_mask'].to(self.device), batch['features'].to(self.device))
                loss = criterion(logits, batch['label'].to(self.device))
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
            metrics = {'epoch': epoch, 'train_loss': float(np.mean(losses) if losses else 0.0)}
            if val_loader is not None:
                val_metrics = self.evaluate_loader(val_loader)
                metrics.update({f'val_{k}': v for k, v in val_metrics.items()})
                if val_metrics['average_precision'] > best_ap:
                    best_ap = val_metrics['average_precision']
                    best_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
            history.append(metrics)
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return history

    def evaluate_loader(self, loader: DataLoader) -> dict:
        self.model.eval()
        ys, scores = [], []
        with torch.no_grad():
            for batch in loader:
                logits = self.model(batch['q_ids'].to(self.device), batch['q_mask'].to(self.device), batch['t_ids'].to(self.device), batch['t_mask'].to(self.device), batch['features'].to(self.device))
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                scores.extend(probs.tolist())
                ys.extend(batch['label'].cpu().numpy().tolist())
        return {
            'roc_auc': float(roc_auc_score(ys, scores)),
            'average_precision': float(average_precision_score(ys, scores)),
            'positive_rate': float(np.mean(ys)),
            'count': int(len(ys)),
        }

    def predict_scores(self, queries: list[str], texts: list[str], batch_size: int = 128) -> np.ndarray:
        rows = [{'query': q, 'text': t, 'label': 0} for q, t in zip(queries, texts)]
        loader = self._make_loader(rows, batch_size=batch_size)
        self.model.eval()
        scores = []
        with torch.no_grad():
            for batch in loader:
                logits = self.model(batch['q_ids'].to(self.device), batch['q_mask'].to(self.device), batch['t_ids'].to(self.device), batch['t_mask'].to(self.device), batch['features'].to(self.device))
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                scores.extend(probs.tolist())
        return np.asarray(scores, dtype=float)

    def save(self, path: str | Path, metadata: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'state_dict': self.model.state_dict(),
            'vocab': self.vocab,
            'config': {'max_q_len': self.max_q_len, 'max_t_len': self.max_t_len},
            'metadata': metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, device: str = 'cpu') -> 'NeuralTenderReranker':
        payload = torch.load(Path(path), map_location=device)
        vocab = payload['vocab']
        model = PairEncoder(vocab_size=len(vocab))
        model.load_state_dict(payload['state_dict'])
        config = payload.get('config', {})
        return cls(vocab=vocab, model=model.to(device), device=device, max_q_len=config.get('max_q_len', 24), max_t_len=config.get('max_t_len', 96))


def split_pairs(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = random.Random(seed)
    groups = list(df['split_group'].fillna(df['qid']).unique())
    rng.shuffle(groups)
    n = len(groups)
    train_g = set(groups[: max(1, int(0.7 * n))])
    val_g = set(groups[max(1, int(0.7 * n)): max(2, int(0.85 * n))])
    test_g = set(groups[max(2, int(0.85 * n)):])
    base = df['split_group'].fillna(df['qid'])
    train = df[base.isin(train_g)].reset_index(drop=True)
    val = df[base.isin(val_g)].reset_index(drop=True)
    test = df[base.isin(test_g)].reset_index(drop=True)
    return train, val, test


def train_and_evaluate(df: pd.DataFrame, model_path: str | Path, report_path: str | Path, device: str = 'cpu') -> dict:
    train_df, val_df, test_df = split_pairs(df)
    vocab = NeuralTenderReranker.build_vocab(train_df)
    reranker = NeuralTenderReranker.create(vocab=vocab, device=device)
    history = reranker.fit(train_df, val_df=val_df, epochs=2, batch_size=128, lr=2e-3)
    test_loader = reranker._make_loader(test_df[['query', 'text', 'label']].to_dict('records'), batch_size=64)
    test_metrics = reranker.evaluate_loader(test_loader)
    report = {
        'train_pairs': int(len(train_df)),
        'val_pairs': int(len(val_df)),
        'test_pairs': int(len(test_df)),
        'history': history,
        'test_metrics': test_metrics,
    }
    reranker.save(model_path, metadata=report)
    Path(report_path).write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report
