"""Split documents into overlapping, paragraph-aware chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    source: str
    chunk_id: int
    text: str


def chunk_text(source: str, text: str, max_words: int = 120, overlap: int = 20) -> list[Chunk]:
    """Greedily pack paragraphs into chunks of <= max_words, carrying `overlap` words forward.

    Paragraphs longer than max_words are split on word windows.
    """
    if max_words <= overlap:
        raise ValueError("max_words must be greater than overlap")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[list[str]] = []
    for para in paragraphs:
        words = para.split()
        if len(words) <= max_words:
            pieces.append(words)
        else:
            step = max_words - overlap
            for i in range(0, len(words), step):
                pieces.append(words[i : i + max_words])
                if i + max_words >= len(words):
                    break

    chunks: list[Chunk] = []
    current: list[str] = []
    for words in pieces:
        if current and len(current) + len(words) > max_words:
            chunks.append(Chunk(source, len(chunks), " ".join(current)))
            # carry overlap forward, but never let it push the next chunk past max_words
            room = max(0, min(overlap, max_words - len(words)))
            current = current[-room:] if room else []
        current = current + words
    if current:
        chunks.append(Chunk(source, len(chunks), " ".join(current)))
    return chunks


def chunk_documents(docs: dict[str, str], **kwargs) -> list[Chunk]:
    out: list[Chunk] = []
    for name, text in docs.items():
        out.extend(chunk_text(name, text, **kwargs))
    return out
