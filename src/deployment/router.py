from __future__ import annotations
from pathlib import Path
from typing import Any
import copy

from src.utils.io import load_yaml, load_json
from src.training.clause_classifier import load_model, predict_with_scores


class AdaptiveRouter:
    def __init__(self, project_root: str | Path, policy_path: str | Path = "configs/route_policy.yaml", risk_weights_path: str | Path = "configs/risk_weights.json"):
        self.project_root = Path(project_root)
        self.policy = load_yaml(self.project_root / policy_path)
        self.risk_weights = load_json(self.project_root / risk_weights_path)
        self.classifier_config = load_json(self.project_root / "configs" / "classifier_config.json")
        self.route_classifier = None
        route_model_path = self.project_root / "models" / "route_classifier.joblib"
        if route_model_path.exists():
            try:
                self.route_classifier = load_model(route_model_path)
            except Exception:
                self.route_classifier = None

    def classify_query_intent(self, question: str) -> tuple[str, str]:
        if self.route_classifier is not None:
            threshold = self.classifier_config["confidence_thresholds"].get("route", 0.75)
            pred = predict_with_scores(self.route_classifier, [question], threshold=threshold, fallback_label="fallback")[0]
            if pred["label"] != "fallback":
                return pred["label"], "route_classifier"

        q = question.lower()
        hints = self.policy.get("query_label_hints", {})
        best_label = "administrative_overview"
        best_score = 0
        for label, keywords in hints.items():
            score = sum(1 for kw in keywords if kw.lower() in q)
            if score > best_score:
                best_label = label
                best_score = score

        if best_label in {"evaluation", "eligibility_compliance"}:
            return "expensive", "keyword_hints"
        if best_label in {"submission", "value_timeline", "scope_deliverables"}:
            return "standard", "keyword_hints"
        return "cheap", "keyword_hints"

    def choose_route(self, question: str) -> dict[str, Any]:
        route_name, source = self.classify_query_intent(question)
        route = copy.deepcopy(self.policy["route_profiles"][route_name])
        route["route_name"] = route_name
        route["route_source"] = source
        route["preferred_clause"] = None
        route["risk_weight"] = 5 if route_name == "expensive" else 3 if route_name == "standard" else 1
        return route
