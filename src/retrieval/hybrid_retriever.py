from __future__ import annotations
from collections import Counter
from typing import List
import math
import re

from src.core.schemas import Chunk, RetrievedChunk
from src.retrieval.index_store import HybridVectorIndex
from src.retrieval.reranker import trained_or_heuristic_rerank


class SimpleBM25Like:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.docs = [self._tokenize(c.text) for c in chunks]
        self.doc_freq = Counter()
        for doc in self.docs:
            for token in set(doc):
                self.doc_freq[token] += 1
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r'[a-zA-Z0-9]+', text.lower())

    def search(self, query: str, top_k: int = 5):
        q_terms = self._tokenize(query)
        n_docs = len(self.docs)
        results = []
        for chunk, doc in zip(self.chunks, self.docs):
            term_counts = Counter(doc)
            dl = len(doc)
            score = 0.0
            for term in q_terms:
                tf = term_counts.get(term, 0)
                if tf == 0:
                    continue
                df = self.doc_freq.get(term, 0) or 1
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                k1, b = 1.5, 0.75
                denom = tf + k1 * (1 - b + b * dl / max(self.avgdl, 1e-9))
                score += idf * ((tf * (k1 + 1)) / denom)
            results.append((chunk, score))
        return sorted(results, key=lambda x: x[1], reverse=True)[:top_k]


class HybridRetriever:
    def __init__(self, chunks: List[Chunk], settings: dict | None = None):
        self.chunks = chunks
        self.settings = settings or {}
        self.bm25 = SimpleBM25Like(chunks)
        self.vector_index = HybridVectorIndex.build(
            chunks,
            backend_name=self.settings.get('embedding_backend', 'auto'),
            openai_model=self.settings.get('embedding_model_openai', 'text-embedding-3-small'),
            local_model=self.settings.get('embedding_model_local', 'all-MiniLM-L6-v2'),
            force_cpu=self.settings.get('embedding_force_cpu', True),
        )
        self.embedding_backend_kind = self.vector_index.embedding_backend.kind
        self.embedding_device = self.vector_index.embedding_backend.device

    def retrieve(
        self,
        query: str,
        top_k_keyword: int = 6,
        top_k_vector: int = 6,
        top_k_final: int = 6,
        use_reranking: bool = True,
    ) -> List[RetrievedChunk]:
        bm25_hits = {c.chunk_id: s for c, s in self.bm25.search(query, top_k=top_k_keyword)}
        vec_hits = {
            item['chunk'].chunk_id: item
            for item in (self.vector_index.query(query, top_k=top_k_vector) if top_k_vector else [])
        }

        all_ids = set(bm25_hits) | set(vec_hits)
        id_to_chunk = {c.chunk_id: c for c in self.chunks}
        results = []
        for cid in sorted(all_ids):
            keyword_score = bm25_hits.get(cid, 0.0)
            vec = vec_hits.get(cid, {})
            vector_score = vec.get('vector_score', 0.0)
            combined = keyword_score + vec.get('combined_score', 0.0)
            results.append(
                RetrievedChunk(
                    chunk=id_to_chunk[cid],
                    keyword_score=float(keyword_score),
                    vector_score=float(vector_score),
                    combined_score=float(combined),
                )
            )
        results.sort(key=lambda x: x.combined_score, reverse=True)
        results = results[: max(top_k_final * 3, top_k_final)]
        if use_reranking:
            results = trained_or_heuristic_rerank(query, results, top_k=top_k_final)
        else:
            results = results[:top_k_final]
        return results
