from __future__ import annotations
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class DocumentPage(BaseModel):
    filename: str
    page_number: int
    text: str


class Chunk(BaseModel):
    chunk_id: str
    filename: str
    page_number: int
    section_title: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    keyword_score: float = 0.0
    vector_score: float = 0.0
    combined_score: float = 0.0


class Citation(BaseModel):
    filename: str
    page: int
    chunk_id: str
    section_title: Optional[str] = None


class QAResponse(BaseModel):
    question: str
    answer: str
    citations: List[Citation]
    confidence: str
    evidence: List[str]
    answer_type: str = "evidence_synthesis"
    route_name: Optional[str] = None
    preferred_clause: Optional[str] = None
    risk_weight: Optional[int] = None
    estimated_compute_units: Optional[float] = None
    evidence_score: Optional[float] = None
    abstain_reason: Optional[str] = None
    contradiction_flags: List[str] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    fields: Dict[str, Any]
    evidence_map: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    completeness_score: float = 0.0


class RiskItem(BaseModel):
    category: str
    severity: str
    message: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)


class CorpusStats(BaseModel):
    document_count: int
    total_pages: int
    total_chunks: int
    average_chunks_per_document: float
