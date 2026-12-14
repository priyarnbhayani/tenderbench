from __future__ import annotations
import re
from collections import defaultdict
from typing import Iterable

from src.core.schemas import Chunk

DATE_RE = re.compile(r"\b(?:\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}(?:,\s*\d{1,2}:\d{2}(?:am|pm))?|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b", re.I)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"https?://[^\s)]+", re.I)
MONEY_RE = re.compile(r"[£$€]\s?[\d,]+(?:\.\d+)?")
DURATION_RE = re.compile(r"\b\d+\s+(?:years?|months?|days?)\b", re.I)

PATTERNS = {
    'dates': DATE_RE,
    'emails': EMAIL_RE,
    'urls': URL_RE,
    'money': MONEY_RE,
    'durations': DURATION_RE,
}
SEVERITY_MAP = {'dates': 'high', 'emails': 'medium', 'urls': 'medium', 'money': 'high', 'durations': 'medium'}

def detect_contradictions(chunks: Iterable[Chunk]) -> list[dict]:
    buckets = defaultdict(lambda: defaultdict(list))
    for chunk in chunks:
        text = chunk.text or ''
        for field, pattern in PATTERNS.items():
            values = sorted(set(m.group(0).strip() for m in pattern.finditer(text)))
            for value in values[:3]:
                buckets[field][value].append({
                    'filename': chunk.filename,
                    'page': chunk.page_number,
                    'chunk_id': chunk.chunk_id,
                    'section_title': chunk.section_title,
                })
    findings = []
    for field, value_map in buckets.items():
        meaningful = {k: v for k, v in value_map.items() if k}
        if len(meaningful) >= 2:
            sample = list(meaningful.items())[:4]
            findings.append({
                'field': field,
                'severity': SEVERITY_MAP.get(field, 'medium'),
                'message': f"Multiple candidate {field} values detected: " + '; '.join(k for k, _ in sample),
                'values': [k for k, _ in sample],
                'citations': [c for _, cites in sample for c in cites[:2]][:6],
            })
    return findings
