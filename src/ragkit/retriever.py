"""Retrievers. TF-IDF works with no downloads; embeddings are an optional upgrade."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .chunking import Chunk


class Retriever(Protocol):
    def fit(self, chunks: list[Chunk]) -> "Retriever": ...
    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]: ...


def _top_k(scores: np.ndarray, chunks: list[Chunk], k: int) -> list[tuple[Chunk, float]]:
    k = min(k, len(chunks))
    idx = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in idx]


class TfidfRetriever:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.chunks: list[Chunk] = []
        self.matrix = None

    def fit(self, chunks: list[Chunk]) -> "TfidfRetriever":
        if not chunks:
            raise ValueError("No chunks to index")
        self.chunks = chunks
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])
        return self

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self.vectorizer.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()  # tf-idf rows are L2-normalised: dot == cosine
        return _top_k(scores, self.chunks, k)


class EmbeddingRetriever:
    """Dense retrieval with sentence-transformers (pip install sentence-transformers)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install sentence-transformers to use EmbeddingRetriever") from e
        self.model = SentenceTransformer(model_name)
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None

    def fit(self, chunks: list[Chunk]) -> "EmbeddingRetriever":  # pragma: no cover
        self.chunks = chunks
        self.embeddings = self.model.encode([c.text for c in chunks], normalize_embeddings=True)
        return self

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:  # pragma: no cover
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return _top_k(self.embeddings @ q, self.chunks, k)


def make_retriever(kind: str = "tfidf") -> Retriever:
    if kind == "tfidf":
        return TfidfRetriever()
    if kind == "embeddings":
        return EmbeddingRetriever()
    raise ValueError(f"Unknown retriever: {kind}")
