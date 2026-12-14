from __future__ import annotations
from pathlib import Path

from src.core.pipeline import RFPPipeline
from src.ingestion.document_loader import collect_document_paths
from src.deployment.cache import DiskCache


class TenderBenchService:
    def __init__(self, project_root: str | Path, settings_path: str | Path = 'configs/settings.yaml'):
        self.project_root = Path(project_root)
        self.pipeline = RFPPipeline(self.project_root / settings_path)
        self.cache = DiskCache(self.project_root / '.cache' / 'tenderbench')

    def _default_corpus_paths(self):
        return collect_document_paths(
            self.project_root / 'data' / 'raw' / 'tenders',
            self.project_root / 'data' / 'raw' / 'official_corpus' / 'documents',
        )

    def process_default_corpus(self):
        return self.pipeline.process_documents(self._default_corpus_paths())

    def answer(self, question: str, adaptive: bool = True):
        cache_key = f"{question}|{adaptive}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached
        state = self.process_default_corpus()
        qa = self.pipeline.answer_question(state['retriever'], question, adaptive=adaptive)
        payload = qa.model_dump()
        self.cache.set(cache_key, payload)
        return payload
