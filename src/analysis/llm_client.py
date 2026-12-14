from __future__ import annotations
import os
import json
from typing import List


def grounded_answer(question: str, evidence_blocks: List[str], citations: List[dict], model: str = "gpt-4o-mini") -> dict | None:
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from openai import OpenAI
        client = OpenAI()
        prompt = {
            "task": "Answer the procurement/tender question ONLY from the evidence.",
            "question": question,
            "evidence_blocks": evidence_blocks,
            "instructions": [
                "Be concise and specific.",
                "If evidence is insufficient, say that clearly.",
                "Do not invent details.",
                "Return JSON with keys: answer, confidence, answer_type."
            ]
        }
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are a careful tender-analysis assistant that answers only from supplied evidence."},
                {"role": "user", "content": json.dumps(prompt)}
            ],
        )
        return json.loads(resp.choices[0].message.content)
    except Exception:
        return None
