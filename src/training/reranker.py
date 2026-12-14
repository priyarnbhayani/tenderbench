from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import re
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


class PairwiseFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for item in X:
            q = str(item['query'])
            t = str(item['text'])
            q_tokens = _tokenize(q)
            t_tokens = _tokenize(t)
            q_set = set(q_tokens)
            t_set = set(t_tokens)
            overlap = len(q_set & t_set)
            union = len(q_set | t_set) or 1
            rows.append([
                len(q_tokens),
                len(t_tokens),
                overlap,
                overlap / max(len(q_set), 1),
                overlap / max(len(t_set), 1),
                overlap / union,
                int(any(term in t.lower() for term in ['award criteria', 'weighting', 'quality', 'price']) and 'criteria' in q.lower()),
                int(any(term in t.lower() for term in ['deadline', 'closing date', 'submission date']) and any(term in q.lower() for term in ['deadline', 'closing date', 'submit'])),
                int(any(term in t.lower() for term in ['email', 'portal', 'electronically', 'https://']) and any(term in q.lower() for term in ['portal', 'submit', 'email', 'where'])),
                int(any(term in t.lower() for term in ['eligibility', 'conditions of participation', 'technical ability', 'financial']) and any(term in q.lower() for term in ['eligibility', 'participation', 'qualification', 'compliance'])),
                int(any(ch.isdigit() for ch in t)),
            ])
        return sparse.csr_matrix(np.asarray(rows, dtype=float))


@dataclass
class TenderReranker:
    vectorizer: TfidfVectorizer
    clf: LogisticRegression
    feature_extractor: PairwiseFeatureExtractor

    @classmethod
    def create(cls) -> 'TenderReranker':
        return cls(
            vectorizer=TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=1),
            clf=LogisticRegression(max_iter=4000, class_weight='balanced'),
            feature_extractor=PairwiseFeatureExtractor(),
        )

    def fit(self, df: pd.DataFrame) -> 'TenderReranker':
        corpus = pd.concat([df['query'].fillna(''), df['text'].fillna('')], axis=0).tolist()
        self.vectorizer.fit(corpus)
        X = self._build_features(df['query'].tolist(), df['text'].tolist())
        y = df['label'].astype(int).to_numpy()
        self.clf.fit(X, y)
        return self

    def _build_features(self, queries: list[str], texts: list[str]):
        pair_rows = [{'query': q, 'text': t} for q, t in zip(queries, texts)]
        handcrafted = self.feature_extractor.transform(pair_rows)
        qv = self.vectorizer.transform(queries)
        tv = self.vectorizer.transform(texts)
        cosine = (qv.multiply(tv)).sum(axis=1)
        cosine = np.asarray(cosine).reshape(-1, 1)
        return sparse.hstack([handcrafted, cosine]).tocsr()

    def predict_scores(self, queries: list[str], texts: list[str]) -> np.ndarray:
        X = self._build_features(queries, texts)
        if hasattr(self.clf, 'predict_proba'):
            return self.clf.predict_proba(X)[:, 1]
        raw = self.clf.decision_function(X)
        return 1.0 / (1.0 + np.exp(-raw))

    def evaluate_cv(self, df: pd.DataFrame, n_splits: int = 3) -> dict:
        queries = df['query'].fillna('').tolist()
        texts = df['text'].fillna('').tolist()
        y = df['label'].astype(int).to_numpy()
        self.vectorizer.fit(pd.concat([df['query'].fillna(''), df['text'].fillna('')], axis=0).tolist())
        X = self._build_features(queries, texts)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = np.zeros(len(df), dtype=float)
        for train_idx, test_idx in cv.split(X, y):
            clf = LogisticRegression(max_iter=4000, class_weight='balanced')
            clf.fit(X[train_idx], y[train_idx])
            if hasattr(clf, 'predict_proba'):
                scores[test_idx] = clf.predict_proba(X[test_idx])[:, 1]
            else:
                raw = clf.decision_function(X[test_idx])
                scores[test_idx] = 1.0 / (1.0 + np.exp(-raw))
        return {
            'roc_auc': float(roc_auc_score(y, scores)),
            'average_precision': float(average_precision_score(y, scores)),
            'positive_rate': float(df['label'].mean()),
            'pair_count': int(len(df)),
        }


def save_reranker(model: TenderReranker, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_reranker(path: str | Path) -> TenderReranker:
    return joblib.load(path)


def write_reranker_report(report: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
