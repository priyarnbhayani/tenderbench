from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
import json

@dataclass
class ModelArtifact:
    name: str
    path: Path
    exists: bool

class ModelRegistry:
    def __init__(self, project_root: str | Path):
        self.project_root = Path(project_root)
        self.model_dir = self.project_root / 'models'

    def list_models(self) -> list[ModelArtifact]:
        known = [
            'neural_reranker.pt',
            'reranker_model.joblib',
            'route_classifier.joblib',
            'clause_classifier_fine.joblib',
            'clause_classifier_merged.joblib',
            'contains_deadline_detector.joblib',
            'contains_portal_or_email_detector.joblib',
            'contains_evaluation_detector.joblib',
            'contains_eligibility_detector.joblib',
            'contains_value_or_duration_detector.joblib',
        ]
        return [ModelArtifact(name=k, path=self.model_dir / k, exists=(self.model_dir / k).exists()) for k in known]

    def summary(self) -> dict:
        models = self.list_models()
        return {
            'available_model_count': sum(1 for m in models if m.exists),
            'models': [{'name': m.name, 'path': str(m.path), 'exists': m.exists} for m in models],
        }

    def write_summary(self, output_path: str | Path) -> Path:
        output_path = Path(output_path)
        output_path.write_text(json.dumps(self.summary(), indent=2), encoding='utf-8')
        return output_path
