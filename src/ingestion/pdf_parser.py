from __future__ import annotations
from pathlib import Path
from typing import List

try:
    import fitz  # PyMuPDF
except ImportError as e:
    raise ImportError(
        "PyMuPDF is required for PDF parsing. Install it with: python -m pip install pymupdf "
        "or run notebooks/00a_install_dependencies.ipynb"
    ) from e

from src.core.schemas import DocumentPage


def parse_pdf(pdf_path: str | Path) -> List[DocumentPage]:
    pdf_path = Path(pdf_path)
    doc = fitz.open(pdf_path)
    pages: List[DocumentPage] = []
    for i, page in enumerate(doc):
        text = page.get_text("text")
        pages.append(
            DocumentPage(
                filename=pdf_path.name,
                page_number=i + 1,
                text=text or "",
            )
        )
    return pages
