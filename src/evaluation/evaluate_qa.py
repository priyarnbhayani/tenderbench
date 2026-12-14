from __future__ import annotations
from typing import Dict


def heuristic_answer_score(answer: str, citations: list[dict]) -> Dict[str, int]:
    score = {
        "correctness": 3,
        "groundedness": 5 if citations else 2,
        "completeness": 3 if len(answer) > 80 else 2,
        "citation_correctness": 5 if citations else 1,
        "format_adherence": 4,
    }
    return score
