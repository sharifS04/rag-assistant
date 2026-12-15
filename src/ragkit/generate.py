"""Answer generation.

* If ANTHROPIC_API_KEY is set (and `anthropic` is installed) an LLM writes a grounded, cited answer.
* Otherwise a deterministic extractive fallback returns the best-matching sentences, so the
  project (and its tests) run with no API key.
"""

from __future__ import annotations

import os
import re

from .chunking import Chunk

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages. Cite passages like [1]. "
    "If the answer is not in the context, say you don't know. Be concise."
)


def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    context = "\n\n".join(f"[{i}] ({c.source}) {c.text}" for i, (c, _) in enumerate(hits, 1))
    return f"Context:\n{context}\n\nQuestion: {question}"


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def extractive_answer(question: str, hits: list[tuple[Chunk, float]], max_sentences: int = 2) -> str:
    q = _tokens(question)
    scored: list[tuple[float, str, int]] = []
    for rank, (chunk, _) in enumerate(hits, 1):
        for sent in re.split(r"(?<=[.!?])\s+", chunk.text):
            overlap = len(q & _tokens(sent))
            if overlap:
                scored.append((overlap, sent.strip(), rank))
    if not scored:
        return "I don't know based on the provided documents."
    scored.sort(key=lambda t: -t[0])
    best = scored[:max_sentences]
    return " ".join(f"{s} [{r}]" for _, s, r in best)


def llm_answer(question: str, hits: list[tuple[Chunk, float]]) -> str:  # pragma: no cover
    import anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=os.getenv("RAG_LLM_MODEL", "claude-sonnet-5-5"),
        max_tokens=400,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(question, hits)}],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def answer(question: str, hits: list[tuple[Chunk, float]]) -> tuple[str, str]:
    """Return (answer, mode) where mode is 'llm' or 'extractive'."""
    if not hits or hits[0][1] <= 0:
        return "I don't know based on the provided documents.", "extractive"
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return llm_answer(question, hits), "llm"
        except Exception:  # pragma: no cover - fall back rather than fail the request
            pass
    return extractive_answer(question, hits), "extractive"
