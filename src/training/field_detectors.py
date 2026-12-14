from __future__ import annotations
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report

from src.training.clause_classifier import KeywordFeaturizer


def build_detector() -> Pipeline:
    return Pipeline([
        ('features', FeatureUnion([
            ('word', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=2, max_features=8000)),
            ('kw', KeywordFeaturizer()),
        ])),
        ('clf', LogisticRegression(max_iter=4000, class_weight='balanced')),
    ])


def fit_detector(df: pd.DataFrame, text_col: str, target_col: str) -> tuple[Pipeline, dict]:
    X = df[text_col].fillna('').tolist()
    y = df[target_col].astype(int).tolist()
    model = build_detector()
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    y_pred = cross_val_predict(model, X, y, cv=cv)
    report = {
        'target': target_col,
        'accuracy': float(accuracy_score(y, y_pred)),
        'f1': float(f1_score(y, y_pred, zero_division=0)),
        'precision': float(precision_score(y, y_pred, zero_division=0)),
        'recall': float(recall_score(y, y_pred, zero_division=0)),
        'classification_report': classification_report(y, y_pred, output_dict=True, zero_division=0),
        'positive_rate': float(np.mean(y)),
        'sample_count': int(len(y)),
    }
    model.fit(X, y)
    return model, report


def save_detector(model: Pipeline, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_detector(path: str | Path) -> Pipeline:
    return joblib.load(path)


def predict_detector(model: Pipeline, texts: list[str], threshold: float = 0.5) -> list[dict]:
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(texts)[:, 1]
    else:
        raw = model.decision_function(texts)
        probs = 1.0 / (1.0 + np.exp(-raw))
    return [
        {'label': int(score >= threshold), 'score': float(score)}
        for score in probs
    ]


def write_detector_report(report: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
