from __future__ import annotations
from typing import List
from src.core.schemas import RiskItem, ExtractionResult

def assess_risks(extraction: ExtractionResult, contradictions: list[dict] | None = None) -> List[RiskItem]:
    f = extraction.fields
    risks: List[RiskItem] = []
    required_fields = ["submission_deadline", "submission_method", "evaluation_criteria", "eligibility_criteria"]
    for field in required_fields:
        if not f.get(field):
            risks.append(RiskItem(category="missing_information", severity="high", message=f"Critical field missing or weakly extracted: {field}", citations=extraction.evidence_map.get(field, [])))

    compliance_text = " ".join(str(f.get(key, "")) for key in ["penalties_or_compliance_clauses", "eligibility_criteria", "mandatory_certifications"]).lower()
    if any(term in compliance_text for term in ["must", "shall", "mandatory", "failure to", "disqual"]):
        risks.append(RiskItem(category="strict_requirement", severity="medium", message="Strict mandatory or exclusionary language detected. A missed requirement could invalidate a submission.", citations=(extraction.evidence_map.get("penalties_or_compliance_clauses", []) + extraction.evidence_map.get("eligibility_criteria", []))[:4]))
    if not f.get("portal_or_email"):
        risks.append(RiskItem(category="submission_risk", severity="medium", message="No clear portal, URL, or email destination was extracted for submission or clarification.", citations=[]))
    if extraction.completeness_score < 0.55:
        risks.append(RiskItem(category="extraction_quality", severity="medium", message="Overall extraction completeness is low. Manual review is strongly recommended before relying on outputs.", citations=[]))
    for contradiction in contradictions or []:
        risks.append(RiskItem(category="contradictory_information", severity=contradiction.get('severity', 'medium'), message=contradiction.get('message', 'Potential contradiction detected.'), citations=contradiction.get('citations', [])))
    if not risks:
        risks.append(RiskItem(category="low_risk", severity="low", message="No major risk patterns detected in the current extraction pass.", citations=[]))
    return risks
