from __future__ import annotations
from pathlib import Path
from typing import Iterable, List
from html import unescape
import re

from src.core.schemas import DocumentPage
from src.ingestion.pdf_parser import parse_pdf

SKIP_FILENAMES = {"readme.md", "readme.txt"}


def _paginate_text(text: str, filename: str, words_per_page: int = 350) -> List[DocumentPage]:
    text = str(text or '').strip()
    if not text:
        return []
    blocks = [x.strip() for x in re.split(r"\n\s*\n+", text) if x.strip()]
    if not blocks:
        blocks = [text]
    pages: List[DocumentPage] = []
    current, page_num = [], 1
    word_budget = 0
    for block in blocks:
        words = block.split()
        if word_budget + len(words) > words_per_page and current:
            pages.append(DocumentPage(filename=filename, page_number=page_num, text="\n\n".join(current)))
            page_num += 1
            current = [block]
            word_budget = len(words)
        else:
            current.append(block)
            word_budget += len(words)
    if current:
        pages.append(DocumentPage(filename=filename, page_number=page_num, text="\n\n".join(current)))
    return pages


def parse_text_document(path: str | Path) -> List[DocumentPage]:
    path = Path(path)
    text = path.read_text(encoding='utf-8', errors='ignore')
    return _paginate_text(text, filename=path.name)


def parse_html_document(path: str | Path) -> List[DocumentPage]:
    path = Path(path)
    raw = path.read_text(encoding='utf-8', errors='ignore')
    raw = re.sub(r'(?is)<script.*?>.*?</script>', ' ', raw)
    raw = re.sub(r'(?is)<style.*?>.*?</style>', ' ', raw)
    raw = re.sub(r'(?i)<br\s*/?>', '\n', raw)
    raw = re.sub(r'(?i)</(p|div|section|article|li|tr|td|th|h1|h2|h3|h4|h5|h6)>', '\n', raw)
    text = re.sub(r'(?s)<[^>]+>', ' ', raw)
    text = unescape(text)
    text = text.replace('\xa0', ' ')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'\s+\n', '\n', text)
    text = re.sub(r'\n\s+', '\n', text)
    return _paginate_text(text, filename=path.name)


def parse_document(path: str | Path) -> List[DocumentPage]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.pdf':
        return parse_pdf(path)
    if suffix in {'.txt', '.md'}:
        return parse_text_document(path)
    if suffix in {'.html', '.htm'}:
        return parse_html_document(path)
    raise ValueError(f'Unsupported document type: {path}')


def collect_document_paths(*directories: Path, suffixes: tuple[str, ...] = ('.pdf', '.txt', '.md', '.html', '.htm')) -> list[Path]:
    files: list[Path] = []
    for directory in directories:
        if not directory.exists():
            continue
        for path in sorted(directory.rglob('*')):
            if not path.is_file():
                continue
            if path.name.lower() in SKIP_FILENAMES:
                continue
            if path.suffix.lower() in suffixes:
                files.append(path)
    return files


def parse_documents(paths: Iterable[str | Path]) -> List[DocumentPage]:
    pages: List[DocumentPage] = []
    for path in paths:
        pages.extend(parse_document(path))
    return pages
