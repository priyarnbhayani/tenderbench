from __future__ import annotations
from pathlib import Path
from typing import Iterable
import re

from src.core.schemas import CorpusStats, QAResponse, Citation
from src.ingestion.document_loader import parse_document, collect_document_paths
from src.ingestion.chunker import build_chunks
from src.retrieval.hybrid_retriever import HybridRetriever
from src.extraction.requirement_extractor import extract_requirements
from src.analysis.risk_engine import assess_risks
from src.analysis.contradiction_detector import detect_contradictions
from src.analysis.llm_client import grounded_answer
from src.reporting.exporter import export_artifacts
from src.utils.io import load_yaml, load_json
from src.utils.text_utils import truncate
from src.deployment.router import AdaptiveRouter
from src.training.clause_classifier import load_model, predict_with_scores
from src.training.field_detectors import load_detector, predict_detector


def _score_sentence(sentence: str, question: str) -> int:
    q_terms = {x.lower() for x in re.findall(r"[A-Za-z0-9]+", question) if len(x) > 3}
    return sum(1 for t in q_terms if t in sentence.lower())


def _evidence_score(retrieved, question: str) -> float:
    if not retrieved:
        return 0.0
    top = retrieved[:3]
    score_parts = []
    for hit in top:
        lexical = _score_sentence(hit.chunk.text[:260], question)
        score_parts.append(float(hit.combined_score) + 0.25 * lexical)
    raw = sum(score_parts) / max(len(score_parts), 1)
    return round(float(min(max(raw / 10.0, 0.0), 1.0)), 3)


def synthesize_answer(question: str, retrieved, use_llm: bool = True, model: str = 'gpt-4o-mini', max_evidence_items: int = 5, route_meta: dict | None = None) -> QAResponse:
    contradiction_flags = []
    if not retrieved:
        return QAResponse(question=question, answer='I could not find enough supporting evidence in the uploaded tender documents.', citations=[], confidence='low', evidence=[], answer_type='insufficient_evidence', route_name=(route_meta or {}).get('route_name'), preferred_clause=(route_meta or {}).get('preferred_clause'), risk_weight=(route_meta or {}).get('risk_weight'), estimated_compute_units=(route_meta or {}).get('compute_units'), evidence_score=0.0, abstain_reason='No retrieved evidence', contradiction_flags=[])

    evidence_sentences = []
    citations = []
    top_chunks = [hit.chunk for hit in retrieved[:max_evidence_items]]
    contradictions = detect_contradictions(top_chunks)
    contradiction_flags = [c['message'] for c in contradictions]
    evidence_score = _evidence_score(retrieved, question)
    for hit in retrieved[:max_evidence_items]:
        sentences = [s.strip() for s in hit.chunk.text.split('. ') if s.strip()]
        best = sorted(sentences, key=lambda s: _score_sentence(s, question), reverse=True)[0] if sentences else hit.chunk.text
        evidence_sentences.append(truncate(best, 240))
        citations.append(Citation(filename=hit.chunk.filename, page=hit.chunk.page_number, chunk_id=hit.chunk.chunk_id, section_title=hit.chunk.section_title))

    risk_weight = (route_meta or {}).get('risk_weight') or 1
    should_abstain = evidence_score < 0.26 or (risk_weight >= 5 and evidence_score < 0.36) or len(contradictions) >= 1
    if should_abstain:
        reason = 'Conflicting values were detected in the supporting evidence.' if contradictions else 'Evidence strength is too low for a confident answer.'
        return QAResponse(question=question, answer='Manual review recommended. The system is abstaining instead of forcing an answer because the evidence is weak or contradictory.', citations=citations, confidence='low', evidence=evidence_sentences, answer_type='abstained', route_name=(route_meta or {}).get('route_name'), preferred_clause=(route_meta or {}).get('preferred_clause'), risk_weight=(route_meta or {}).get('risk_weight'), estimated_compute_units=(route_meta or {}).get('compute_units'), evidence_score=evidence_score, abstain_reason=reason, contradiction_flags=contradiction_flags)

    if use_llm:
        llm_result = grounded_answer(question, evidence_sentences, [c.model_dump() for c in citations], model=model)
        if llm_result and 'answer' in llm_result:
            return QAResponse(question=question, answer=llm_result.get('answer', 'No answer.'), citations=citations, confidence=llm_result.get('confidence', 'medium'), evidence=evidence_sentences, answer_type=llm_result.get('answer_type', 'grounded_llm'), route_name=(route_meta or {}).get('route_name'), preferred_clause=(route_meta or {}).get('preferred_clause'), risk_weight=(route_meta or {}).get('risk_weight'), estimated_compute_units=(route_meta or {}).get('compute_units'), evidence_score=evidence_score, contradiction_flags=contradiction_flags)

    answer = 'Based on the retrieved tender evidence, the most relevant supporting snippets are shown below. This answer stays grounded in the cited material.'
    confidence = 'high' if len(evidence_sentences) >= 3 and evidence_score >= 0.48 else 'medium'
    return QAResponse(question=question, answer=answer, citations=citations, confidence=confidence, evidence=evidence_sentences, answer_type='evidence_synthesis', route_name=(route_meta or {}).get('route_name'), preferred_clause=(route_meta or {}).get('preferred_clause'), risk_weight=(route_meta or {}).get('risk_weight'), estimated_compute_units=(route_meta or {}).get('compute_units'), evidence_score=evidence_score, contradiction_flags=contradiction_flags)


class RFPPipeline:
    def __init__(self, settings_path: str | Path = 'configs/settings.yaml'):
        self.settings_path = Path(settings_path).resolve()
        self.project_root = self.settings_path.parent.parent
        self.settings = load_yaml(self.settings_path)
        self.classifier_cfg = load_json(self.project_root / 'configs' / 'classifier_config.json')
        self.router = AdaptiveRouter(project_root=self.project_root, policy_path='configs/route_policy.yaml', risk_weights_path='configs/risk_weights.json')
        self.fine_classifier = None
        self.route_classifier = None
        self.field_detectors = {}
        fine_model_path = self.project_root / 'models' / 'clause_classifier_fine.joblib'
        route_model_path = self.project_root / 'models' / 'route_classifier.joblib'
        if fine_model_path.exists():
            try:
                self.fine_classifier = load_model(fine_model_path)
            except Exception:
                self.fine_classifier = None
        if route_model_path.exists():
            try:
                self.route_classifier = load_model(route_model_path)
            except Exception:
                self.route_classifier = None
        for detector_name in ['contains_deadline','contains_portal_or_email','contains_evaluation','contains_eligibility','contains_value_or_duration']:
            path = self.project_root / 'models' / f'{detector_name}_detector.joblib'
            if path.exists():
                try:
                    self.field_detectors[detector_name] = load_detector(path)
                except Exception:
                    pass

    def _annotate_chunks(self, chunks):
        if not chunks:
            return chunks
        texts = [c.text for c in chunks]
        if self.fine_classifier is not None:
            fine_threshold = self.classifier_cfg['confidence_thresholds'].get('fine', 0.85)
            fine_predictions = predict_with_scores(self.fine_classifier, texts, threshold=fine_threshold, fallback_label='uncertain')
            for chunk, pred in zip(chunks, fine_predictions):
                chunk.metadata['predicted_clause'] = pred['label']
                chunk.metadata['predicted_clause_raw'] = pred['raw_label']
                chunk.metadata['predicted_clause_score'] = pred['score']
        if self.route_classifier is not None:
            route_threshold = self.classifier_cfg['confidence_thresholds'].get('route', 0.75)
            route_predictions = predict_with_scores(self.route_classifier, texts, threshold=route_threshold, fallback_label='fallback')
            for chunk, pred in zip(chunks, route_predictions):
                chunk.metadata['predicted_route'] = pred['label']
                chunk.metadata['predicted_route_raw'] = pred['raw_label']
                chunk.metadata['predicted_route_score'] = pred['score']
        for detector_name, model in self.field_detectors.items():
            preds = predict_detector(model, texts)
            for chunk, pred in zip(chunks, preds):
                chunk.metadata[detector_name] = bool(pred['label'])
                chunk.metadata[f'{detector_name}_score'] = float(pred['score'])
        return chunks

    def process_documents(self, pdf_paths: Iterable[str | Path]):
        all_pages, all_chunks = [], []
        chunk_size = self.settings.get('chunk_size_words', 220)
        chunk_overlap = self.settings.get('chunk_overlap_words', 45)
        if self.settings.get('dense_chunking', False):
            chunk_size = self.settings.get('dense_chunk_size_words', 90)
            chunk_overlap = self.settings.get('dense_chunk_overlap_words', 20)
        for path in pdf_paths:
            pages = parse_document(path)
            chunks = build_chunks(pages, chunk_size_words=chunk_size, chunk_overlap_words=chunk_overlap)
            all_pages.extend(pages)
            all_chunks.extend(chunks)

        all_chunks = self._annotate_chunks(all_chunks)
        retriever = HybridRetriever(all_chunks, settings=self.settings)
        extraction = extract_requirements(all_chunks)
        contradictions = detect_contradictions(all_chunks)
        risks = assess_risks(extraction, contradictions=contradictions)

        doc_count = len({p.filename for p in all_pages})
        stats = CorpusStats(document_count=doc_count, total_pages=len(all_pages), total_chunks=len(all_chunks), average_chunks_per_document=round(len(all_chunks) / max(doc_count, 1), 2))
        return {'pages': all_pages, 'chunks': all_chunks, 'retriever': retriever, 'extraction': extraction, 'contradictions': contradictions, 'risks': risks, 'stats': stats}

    def _boost_hits_for_route(self, hits, route_name: str):
        for hit in hits:
            predicted_route = hit.chunk.metadata.get('predicted_route')
            predicted_clause = hit.chunk.metadata.get('predicted_clause')
            if predicted_route == route_name:
                hit.combined_score += 2.0
            if route_name == 'expensive' and predicted_clause in {'evaluation', 'eligibility_compliance'}:
                hit.combined_score += 1.5
        hits.sort(key=lambda x: x.combined_score, reverse=True)
        return hits

    def retrieve_for_question(self, retriever: HybridRetriever, question: str, adaptive: bool = True):
        if adaptive:
            route = self.router.choose_route(question)
            hits = retriever.retrieve(query=question, top_k_keyword=route['top_k_keyword'], top_k_vector=route['top_k_vector'], top_k_final=route['top_k_final'], use_reranking=route['use_reranking'])
            hits = self._boost_hits_for_route(hits, route['route_name'])
            return route, hits
        route = {'route_name': 'static', 'preferred_clause': None, 'risk_weight': None, 'compute_units': 2.0}
        hits = retriever.retrieve(query=question, top_k_keyword=self.settings['top_k_keyword'], top_k_vector=self.settings['top_k_vector'], top_k_final=self.settings['top_k_final'], use_reranking=self.settings.get('use_reranking', True))
        return route, hits

    def answer_question(self, retriever: HybridRetriever, question: str, adaptive: bool = True) -> QAResponse:
        route, hits = self.retrieve_for_question(retriever, question, adaptive=adaptive)
        return synthesize_answer(question=question, retrieved=hits, use_llm=((route.get('use_llm', False)) and self.settings.get('use_llm_answering', True)) if adaptive else self.settings.get('use_llm_answering', True), model=self.settings.get('chat_model', 'gpt-4o-mini'), max_evidence_items=self.settings.get('max_evidence_items', 5), route_meta=route)

    def export(self, qa_response, extraction, risks, corpus_summary=None):
        output_dir = self.project_root / self.settings['output_dir']
        return export_artifacts(output_dir=output_dir, qa_response=qa_response, extraction=extraction, risks=risks, corpus_summary=corpus_summary)
