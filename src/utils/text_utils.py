from __future__ import annotations
import re
from typing import Iterable, List


def normalize_whitespace(text: str) -> str:
    text = text or ""
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def split_words(text: str) -> List[str]:
    return normalize_whitespace(text).split()


def chunk_words(words: List[str], chunk_size: int, overlap: int) -> Iterable[List[str]]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        yield words[start:end]
        if end == len(words):
            break
        start = end - overlap


def split_sentences(text: str) -> List[str]:
    raw = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [normalize_whitespace(x) for x in raw if normalize_whitespace(x)]


def guess_section_title(text: str) -> str:
    raw_lines = re.split(r"\n+", text)
    lines = [ln.strip() for ln in raw_lines if ln.strip()]
    upper_candidates = []
    for line in lines[:12]:
        compact = normalize_whitespace(line)
        if len(compact) < 120 and not compact.endswith("."):
            if compact.isupper() or re.match(r"^(section|part|lot|appendix|schedule|scope|evaluation)\b", compact, flags=re.I):
                upper_candidates.append(compact)
    if upper_candidates:
        return upper_candidates[0]
    for line in lines[:8]:
        compact = normalize_whitespace(line)
        if len(compact) < 120 and not compact.endswith("."):
            return compact
    return "Unknown Section"


def find_lines_with_keywords(text: str, keywords: list[str]) -> list[str]:
    results = []
    for sentence in split_sentences(text):
        if any(k.lower() in sentence.lower() for k in keywords):
            results.append(sentence)
    return results


def truncate(text: str, n: int = 220) -> str:
    text = normalize_whitespace(text)
    return text if len(text) <= n else text[: n - 3] + "..."
