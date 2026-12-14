from __future__ import annotations
from typing import Iterable
import time
import pandas as pd

from src.deployment.router import AdaptiveRouter


QUESTION_TO_CLAUSE_OVERRIDES = {
    "what is the enquiry deadline?": "submission",
    "what is the tender submission deadline?": "submission",
    "what is the submission deadline?": "submission",
    "what is the estimated contract value?": "value_timeline",
    "what is the total estimated value?": "value_timeline",
    "what is the framework duration and extension option?": "value_timeline",
    "what is the contract duration?": "value_timeline",
    "what are the award criteria and weightings?": "evaluation",
    "what are the award criteria?": "evaluation",
    "what are the evaluation criteria?": "evaluation",
    "can tenders be submitted electronically?": "submission",
    "how should the tender be submitted?": "submission",
    "where should the tender be submitted?": "submission",
    "what email should communication be sent to?": "contact",
    "who is the contracting authority?": "contact",
    "what are the participation conditions?": "eligibility_compliance",
    "are there conditions of participation?": "eligibility_compliance",
    "what risks to contract performance are listed?": "eligibility_compliance",
    "what capabilities must suppliers demonstrate?": "eligibility_compliance",
    "what types of lots are included?": "scope_deliverables",
    "how many suppliers are intended to be appointed to each lot?": "scope_deliverables",
}

def expected_clause_for_question(question: str, router: AdaptiveRouter) -> str:
    q = question.strip().lower()
    if q in QUESTION_TO_CLAUSE_OVERRIDES:
        return QUESTION_TO_CLAUSE_OVERRIDES[q]
    return router.classify_query_intent(question)


def retrieval_success(hits, expected_clause: str, top_k: int = 3) -> int:
    top_hits = hits[:top_k]
    for hit in top_hits:
        label = hit.chunk.metadata.get("predicted_clause") or hit.chunk.metadata.get("seed_clause_label")
        if label == expected_clause:
            return 1
    return 0


def run_static_vs_adaptive_benchmark(retriever, questions_df: pd.DataFrame, router: AdaptiveRouter):
    rows = []

    for _, row in questions_df.iterrows():
        question = row["question"]
        expected_clause = row["expected_clause"]
        risk_weight = int(row["risk_weight"])

        # Static pipeline
        t0 = time.perf_counter()
        static_hits = retriever.retrieve(
            query=question,
            top_k_keyword=8,
            top_k_vector=8,
            top_k_final=6,
            use_reranking=True,
        )
        static_latency_ms = (time.perf_counter() - t0) * 1000.0
        static_success = retrieval_success(static_hits, expected_clause, top_k=3)

        # Adaptive pipeline
        route = router.choose_route(question)
        t1 = time.perf_counter()
        adaptive_hits = retriever.retrieve(
            query=question,
            top_k_keyword=route["top_k_keyword"],
            top_k_vector=route["top_k_vector"],
            top_k_final=route["top_k_final"],
            use_reranking=route["use_reranking"],
        )
        # clause-aware boost
        preferred = route["preferred_clause"]
        adaptive_hits.sort(key=lambda h: (h.chunk.metadata.get("predicted_clause") == preferred, h.combined_score), reverse=True)
        adaptive_latency_ms = (time.perf_counter() - t1) * 1000.0
        adaptive_success = retrieval_success(adaptive_hits, expected_clause, top_k=3)

        rows.append({
            "question": question,
            "expected_clause": expected_clause,
            "risk_weight": risk_weight,
            "static_success": static_success,
            "adaptive_success": adaptive_success,
            "static_latency_ms": round(static_latency_ms, 3),
            "adaptive_latency_ms": round(adaptive_latency_ms, 3),
            "static_compute_units": 3.0,
            "adaptive_compute_units": float(route["compute_units"]),
            "adaptive_route": route["route_name"],
            "adaptive_preferred_clause": preferred,
        })

    return pd.DataFrame(rows)
