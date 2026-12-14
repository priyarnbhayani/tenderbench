from __future__ import annotations
from pathlib import Path
from typing import Iterable
import json
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix


class KeywordFeaturizer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.keyword_groups = {
            'submission_signal': ['submission', 'deadline', 'enquiry', 'portal', 'electronically', 'submitted', 'language'],
            'evaluation_signal': ['award criteria', 'weighting', 'quality', 'price', 'social value', 'scoring'],
            'eligibility_signal': ['participation', 'eligibility', 'technical ability', 'legal', 'financial', 'compliance', 'risk', 'suitability'],
            'contact_signal': ['email', 'contact', 'authority', 'organisation', 'website', 'telephone'],
            'value_signal': ['estimated value', 'contract dates', 'extension', 'vat', 'duration', 'months', 'years'],
            'scope_signal': ['scope', 'services', 'lots', 'supplier', 'deliverables', 'requirements', 'framework'],
        }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            t = str(text).lower()
            rows.append([sum(kw in t for kw in kws) for kws in self.keyword_groups.values()])
        return sparse.csr_matrix(np.asarray(rows, dtype=float))


def load_classifier_config(project_root: str | Path) -> dict:
    path = Path(project_root) / 'configs' / 'classifier_config.json'
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def add_label_views(df: pd.DataFrame, project_root: str | Path) -> pd.DataFrame:
    cfg = load_classifier_config(project_root)
    merge_map = cfg['merge_map']
    route_map = cfg['route_map']
    out = df.copy()
    out['merged_label'] = out['clause_label'].map(merge_map)
    out['route_label'] = out['merged_label'].map(route_map)
    return out


def build_logreg() -> Pipeline:
    return Pipeline([
        ('features', FeatureUnion([
            ('word', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=2, max_features=8000)),
            ('kw', KeywordFeaturizer()),
        ])),
        ('clf', OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear'))),
    ])


def get_models() -> dict:
    return {
        'word_logreg': build_logreg(),
    }


def evaluate_model(df: pd.DataFrame, label_col: str, model_name: str, model: Pipeline) -> dict:
    X = df['text'].fillna('').tolist()
    y = df[label_col].tolist()
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    y_pred = cross_val_predict(model, X, y, cv=cv, n_jobs=1)
    report = classification_report(y, y_pred, output_dict=True, zero_division=0)
    labels = sorted(df[label_col].dropna().unique())
    cm = confusion_matrix(y, y_pred, labels=labels)
    return {
        'model_name': model_name,
        'label_mode': label_col,
        'accuracy': float(accuracy_score(y, y_pred)),
        'macro_f1': float(f1_score(y, y_pred, average='macro')),
        'labels': labels,
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
    }


def compare_models(df: pd.DataFrame, label_col: str) -> list[dict]:
    results = []
    for name, model in get_models().items():
        results.append(evaluate_model(df, label_col=label_col, model_name=name, model=model))
    results.sort(key=lambda x: (x['macro_f1'], x['accuracy']), reverse=True)
    return results


def fit_best_model(df: pd.DataFrame, label_col: str) -> tuple[str, Pipeline, list[dict]]:
    comparisons = compare_models(df, label_col=label_col)
    best_name = comparisons[0]['model_name']
    best_model = get_models()[best_name]
    best_model.fit(df['text'].fillna('').tolist(), df[label_col].tolist())
    return best_name, best_model, comparisons


def save_model(model: Pipeline, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str | Path):
    return joblib.load(path)

def _extract_confidence_from_pipeline(model: Pipeline, texts: list[str]) -> list[float]:
    clf = model.named_steps['clf']
    feats = model.named_steps['features'].transform(texts)

    # Preferred path: decision scores
    if hasattr(clf, "decision_function"):
        raw = clf.decision_function(feats)
        raw = np.asarray(raw)
        if raw.ndim == 1:
            return [float(abs(x)) for x in raw]
        return [float(np.max(row)) for row in raw]

    # Fallback path: class probabilities
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(feats)
        probs = np.asarray(probs)
        if probs.ndim == 1:
            return [float(max(p, 1.0 - p)) for p in probs]
        return [float(np.max(row)) for row in probs]

    # Last resort: no confidence interface available
    preds = clf.predict(feats)
    return [1.0 for _ in preds]


def predict_with_scores(model, texts: Iterable[str], threshold: float | None = None, fallback_label: str = 'uncertain') -> list[dict]:
    texts = list(texts)
    preds = list(model.predict(texts))
    scores = _extract_confidence_from_pipeline(model, texts)
    out = []
    for label, score in zip(preds, scores):
        final_label = label
        if threshold is not None and score < threshold:
            final_label = fallback_label
        out.append({'label': final_label, 'raw_label': label, 'score': float(score)})
    return out


def write_report(report: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
