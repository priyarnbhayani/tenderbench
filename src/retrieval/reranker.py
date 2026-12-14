from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from typing import List
import re

from src.core.schemas import RetrievedChunk
from src.training.reranker import load_reranker as load_legacy_reranker
from src.training.neural_reranker import NeuralTenderReranker

def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9]+", text.lower()))

@lru_cache(maxsize=1)
def _load_trained_reranker():
    project_root = Path(__file__).resolve().parents[2]
    neural_path = project_root / 'models' / 'neural_reranker.pt'
    if neural_path.exists():
        try:
            return ('neural', NeuralTenderReranker.load(neural_path, device='cpu'))
        except Exception:
            pass
    model_path = project_root / 'models' / 'reranker_model.joblib'
    if model_path.exists():
        try:
            return ('legacy', load_legacy_reranker(model_path))
        except Exception:
            return None
    return None

def heuristic_rerank(query: str, hits: List[RetrievedChunk], top_k: int = 5) -> List[RetrievedChunk]:
    q_terms = _tokenize(query)
    reranked = []
    for hit in hits:
        c_terms = _tokenize(hit.chunk.text)
        overlap = len(q_terms & c_terms)
        bonus = 0.0
        if 'deadline' in query.lower() and any(x in hit.chunk.text.lower() for x in ['deadline', 'closing date', 'submission date']):
            bonus += 5.0
        if 'evaluation' in query.lower() and 'award criteria' in hit.chunk.text.lower():
            bonus += 5.0
        if 'eligibility' in query.lower() and any(x in hit.chunk.text.lower() for x in ['eligibility', 'conditions of participation']):
            bonus += 5.0
        hit.combined_score = hit.combined_score + overlap + bonus
        reranked.append(hit)
    reranked.sort(key=lambda x: x.combined_score, reverse=True)
    return reranked[:top_k]

def trained_or_heuristic_rerank(query: str, hits: List[RetrievedChunk], top_k: int = 5) -> List[RetrievedChunk]:
    loaded = _load_trained_reranker()
    if loaded is None or not hits:
        return heuristic_rerank(query, hits, top_k=top_k)
    kind, model = loaded
    queries = [query] * len(hits)
    texts = [hit.chunk.text for hit in hits]
    scores = model.predict_scores(queries, texts)
    for hit, score in zip(hits, scores):
        hit.combined_score = float(hit.combined_score + (4.5 * float(score)))
        hit.chunk.metadata['trained_reranker_score'] = float(score)
        hit.chunk.metadata['trained_reranker_kind'] = kind
    hits.sort(key=lambda x: x.combined_score, reverse=True)
    return hits[:top_k]
