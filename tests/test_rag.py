import json

import pytest
from fastapi.testclient import TestClient

from ragkit import api, evaluate
from ragkit.chunking import chunk_text
from ragkit.generate import extractive_answer
from ragkit.pipeline import RagPipeline


@pytest.fixture(scope="module")
def pipe():
    p = RagPipeline()
    p.index_directory("docs")
    return p


def test_chunking_respects_max_words():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_text("a.txt", text, max_words=100, overlap=10)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 100 for c in chunks)


def test_chunking_overlap_carries_context():
    paras = "\n\n".join(" ".join(f"p{p}w{i}" for i in range(60)) for p in range(4))
    chunks = chunk_text("a.txt", paras, max_words=100, overlap=10)
    assert len(chunks) >= 2
    tail = chunks[0].text.split()[-10:]
    assert tail == chunks[1].text.split()[:10]


def test_chunking_rejects_bad_params():
    with pytest.raises(ValueError):
        chunk_text("a", "hello", max_words=10, overlap=10)


def test_retrieval_finds_right_source(pipe):
    hits = pipe.retrieve("how long is the frame warranty", k=1)
    assert hits[0][0].source == "warranty.md"


def test_retrieval_quality_floor(pipe):
    qa = json.load(open("eval/qa.json"))
    result = evaluate.evaluate(pipe, qa, k=3)
    assert result["hit@3"] >= 0.85, result["misses"]
    assert result["mrr"] >= 0.7


def test_answer_has_citation_and_sources(pipe):
    a = pipe.ask("How much is express delivery?")
    assert "9.99" in a.answer
    assert a.sources[0]["source"] == "shipping.md"


def test_unanswerable_question_says_unknown(pipe):
    a = pipe.ask("zzzz qqqq xxxx")
    assert "don't know" in a.answer.lower()


def test_extractive_handles_no_overlap():
    assert "don't know" in extractive_answer("zzz", []).lower()


def test_empty_index_raises():
    with pytest.raises(RuntimeError):
        RagPipeline().retrieve("anything")


def test_api_roundtrip(monkeypatch):
    monkeypatch.setattr(api, "DOCS_DIR", "docs")
    with TestClient(api.app) as c:
        assert c.get("/health").json()["chunks_indexed"] > 0
        r = c.post("/ask", json={"question": "How long are refunds?", "k": 2})
        assert r.status_code == 200
        body = r.json()
        assert body["sources"] and body["mode"] in {"llm", "extractive"}
        assert c.post("/ask", json={"question": "hi"}).status_code == 422


def test_api_ingest_custom_docs(monkeypatch):
    monkeypatch.setattr(api, "DOCS_DIR", "does-not-exist")
    with TestClient(api.app) as c:
        assert c.post("/ask", json={"question": "anything here"}).status_code == 409
        c.post("/ingest", json={"documents": {"x.md": "The office dog is called Biscuit."}})
        r = c.post("/ask", json={"question": "What is the office dog called?"})
        assert "Biscuit" in r.json()["answer"]
