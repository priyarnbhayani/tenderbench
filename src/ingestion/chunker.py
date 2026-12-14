from __future__ import annotations
from typing import List
from src.core.schemas import DocumentPage, Chunk
from src.utils.text_utils import split_words, chunk_words, guess_section_title, normalize_whitespace


def build_chunks(
    pages: List[DocumentPage],
    chunk_size_words: int = 220,
    chunk_overlap_words: int = 45,
) -> List[Chunk]:
    chunks: List[Chunk] = []
    for page in pages:
        page_text = page.text or ""
        words = split_words(page_text)
        section = guess_section_title(page_text)
        for idx, word_block in enumerate(chunk_words(words, chunk_size_words, chunk_overlap_words), start=1):
            text = normalize_whitespace(" ".join(word_block))
            if not text:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{page.filename}-p{page.page_number}-c{idx}",
                    filename=page.filename,
                    page_number=page.page_number,
                    section_title=section,
                    text=text,
                    metadata={
                        "word_count": len(word_block),
                        "page_number": page.page_number,
                        "filename": page.filename,
                        "section_title": section,
                    },
                )
            )
    return chunks
