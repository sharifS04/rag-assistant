"""End-to-end RAG pipeline: index documents, then ask questions."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import generate, loader
from .chunking import Chunk, chunk_documents
from .retriever import Retriever, make_retriever


@dataclass
class Answer:
    question: str
    answer: str
    mode: str
    sources: list[dict] = field(default_factory=list)


class RagPipeline:
    def __init__(self, retriever: str | Retriever = "tfidf", max_words: int = 120, overlap: int = 20):
        self.retriever = make_retriever(retriever) if isinstance(retriever, str) else retriever
        self.max_words, self.overlap = max_words, overlap
        self.chunks: list[Chunk] = []

    def index(self, docs: dict[str, str]) -> int:
        self.chunks = chunk_documents(docs, max_words=self.max_words, overlap=self.overlap)
        self.retriever.fit(self.chunks)
        return len(self.chunks)

    def index_directory(self, directory: str) -> int:
        return self.index(loader.load_directory(directory))

    def retrieve(self, question: str, k: int = 3):
        if not self.chunks:
            raise RuntimeError("Index is empty: call index() first")
        return self.retriever.search(question, k)

    def ask(self, question: str, k: int = 3) -> Answer:
        hits = self.retrieve(question, k)
        text, mode = generate.answer(question, hits)
        sources = [
            {"source": c.source, "chunk_id": c.chunk_id, "score": round(s, 4), "text": c.text} for c, s in hits
        ]
        return Answer(question, text, mode, sources)
