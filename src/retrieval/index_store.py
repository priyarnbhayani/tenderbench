from __future__ import annotations
from dataclasses import dataclass
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.core.schemas import Chunk
from src.retrieval.embeddings import EmbeddingBackend


@dataclass
class HybridVectorIndex:
    vectorizer: TfidfVectorizer
    tfidf_matrix: any
    embedding_backend: EmbeddingBackend
    embedding_matrix: np.ndarray | None
    chunks: List[Chunk]

    @classmethod
    def build(
        cls,
        chunks: List[Chunk],
        backend_name: str = "auto",
        openai_model: str = "text-embedding-3-small",
        local_model: str = "all-MiniLM-L6-v2",
        force_cpu: bool = True,
    ) -> "HybridVectorIndex":
        corpus = [c.text for c in chunks]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(corpus)

        emb_backend = EmbeddingBackend(
            backend_name=backend_name,
            openai_model=openai_model,
            local_model=local_model,
            force_cpu=force_cpu,
        )
        emb_matrix = emb_backend.encode(corpus)

        return cls(
            vectorizer=vectorizer,
            tfidf_matrix=tfidf_matrix,
            embedding_backend=emb_backend,
            embedding_matrix=emb_matrix,
            chunks=chunks,
        )

    def query(self, text: str, top_k: int = 5):
        q = self.vectorizer.transform([text])
        tfidf_scores = (self.tfidf_matrix @ q.T).toarray().ravel()

        embed_scores = np.zeros(len(self.chunks), dtype=float)
        if self.embedding_matrix is not None:
            q_emb = self.embedding_backend.encode([text])
            if q_emb is not None:
                qv = q_emb[0]
                denom = (np.linalg.norm(self.embedding_matrix, axis=1) * np.linalg.norm(qv) + 1e-12)
                embed_scores = (self.embedding_matrix @ qv) / denom

        combined = 0.35 * tfidf_scores + 0.65 * embed_scores
        idx = np.argsort(combined)[::-1][:top_k]
        return [
            {
                "chunk": self.chunks[i],
                "vector_score": float(embed_scores[i]),
                "tfidf_score": float(tfidf_scores[i]),
                "combined_score": float(combined[i]),
                "backend": self.embedding_backend.kind,
                "device": self.embedding_backend.device,
            }
            for i in idx
        ]
